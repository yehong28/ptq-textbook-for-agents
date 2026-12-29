# KV-cache quantization

A decoder may read the same key thousands of times. Even a small implementation choice, such as whether to rotate that key before storing it, can put extra work on every one of those reads. Start with the two operations the cache must support.

## Core

### Keys select and values contribute

For a single head, write the visible keys and values as columns of $K,V$ of shape $[d_h,T]$. The query $q$ and keys include positional rotation where applicable. One attention output is

$$p=\mathrm{softmax}(K^\top q/\sqrt{d_h}),\qquad y=Vp.$$

Replace the cache with its reconstruction. Let $\Delta$ denote reconstructed minus original throughout this calculation. At fixed $q$, the following identity is exact.

$$\Delta y=\Delta Vp+V\Delta p+\Delta V\Delta p.$$

The value error averages with the attention weights. An error on a single token passes straight through when that token gets all the mass. To see which key errors matter, differentiate the softmax. With logit perturbations $a_t=q^\top\Delta k_t/\sqrt{d_h}$, the first-order contribution from keys is

$$V\Delta p\ \approx\ \sum_t p_t(v_t-y)a_t.$$

Adding the same number to every logit has zero effect, even for a large shift. Moving attention between identical values is equally harmless. With two equally likely scalar values $-4$ and $4$, raising just the second logit by $0.1$ changes the output by about $0.2$. Replace both values with $4$ and the change vanishes.

**A first test.** Save queries as well as keys and values. Reconstruct the latter two independently. Measure the change in $y$ on the original queries. Cache reconstruction error alone omits both the query direction and the distance between competing values.

### A cache that can append immediately

Use one symmetric INT8 scale per head and position for keys, and another for values. In this baseline rotate each key before coding. The following PyTorch functions accept tensors shaped $[B,h,T,d_h]$. Reduction along the last axis makes every position independent.

``````python
import torch

def encode(x):
    peak = x.float().abs().amax(-1, keepdim=True)
    s = torch.where(peak > 0, peak / 127, 1.)
    c = (x.float() / s).round().clamp(-127, 127)
    return c.to(torch.int8), s.half()

def decode(c, s):
    return c.float() * s.float()
``````

The codes use FP32 scales before casting. Test very small and large nonzero scales for underflow or overflow in the stored FP16 field. If necessary, retain FP32 scales or bound the scale before both rounding and storage.

Append codes and scales into preallocated slots. An attention reference can decode the visible prefix, then compute the usual products. Materializing that entire prefix every step makes a poor latency baseline for a kernel that decodes tiles in registers. Use it to check numerics first.

For 32 layers, eight stored heads, width 128 and 32,768 positions, one sequence holds $2^{31}$ scalars. Full FP16 costs 4,096 MiB. With INT8 plus two scale bytes per vector of 128 scalars, the payload is 2,080 MiB. Pushing to two bits makes extreme coordinates far more expensive in lost resolution. Which coordinates should share the same step?

## Methods

### KIVI chooses an axis and a time to commit

A key channel with large magnitude across many tokens can dominate the range of each token vector. Give that channel its own scale by grouping $G$ consecutive positions at fixed head and channel. For a value, group $G$ adjacent channels in one token. A large value then coarsens part of one token, limiting its influence on other positions. This asymmetry is motivated by the models studied in [KIVI, Table 1 and Figure 2](https://arxiv.org/pdf/2402.02750v2#page=3). Test it on your own heads.

For each group with minimum $l$ and maximum $u$, a two-bit reconstruction uses

$$s=(u-l)/3,\qquad c=\mathrm{round}((x-l)/s),\qquad \hat x=l+sc.$$

A constant group can use zero codes and return $l$ directly. Value groups become available as soon as a token arrives. Key groups need future tokens. Updating the range of a partially filled group would invalidate the codes already written.

KIVI keeps two full-precision buffers of different ages. Choose a residual length $R$ divisible by $G$. During single-token decoding, append the new key and value.

- At $R$ keys, quantize the entire key buffer in groups of $G$, then empty it.

- Above $R$ values, quantize just the oldest value across its channels. Retain the recent $R$.

For prompt prefill, partition the completed prompt into the same persistent regions in one pass. Keep the sequence order consistent when combining attention scores. The split between packed and full keys generally differs from the split used for values. One softmax must span all visible keys.

### Account for the resident state

Assume packed two-bit codes, one FP16 minimum and one FP16 step per 32 scalars. The packed region costs $2+32/32=3$ bits per scalar. [KIVI’s packing routine, lines 220–252](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/new_pack.py), stores the two statistics in the input dtype and packs 16 two-bit codes per 32-bit word.

For one sequence of length $T$ across $L$ layers with $h$ stored KV heads of width $d_h$, the ideal resident bytes after each update are

$$M=\frac{Lhd_h}{8}\left[6T+13(r_K+r_V)\right],$$

$$r_K=T-R\lfloor T/R\rfloor,\qquad r_V=\min(T,R).$$

Each remaining full scalar adds 13 bits over its packed price. For $L=32$, $h=8$, $d_h=128$ and $R=32$, the prediction in MiB is

| Tokens | Full keys | Full values | Cache | All FP16 |
| --- | --- | --- | --- | --- |
| 31 | 31 | 31 | 3.875 | 3.875 |
| 32 | 0 | 32 | 2.375 | 4 |
| 1,024 | 0 | 32 | 25.625 | 128 |
| 32,768 | 0 | 32 | 769.625 | 4,096 |

This is a capacity calculation for a hypothetical layout. Grouped-query attention saves these bytes only if the cache retains the smaller head count. Check for physical replication. The specific attention path examined below requires one query head per KV head.

For concurrent requests, sum over actual lengths, account for shared prefix pages once, then count allocated pages and scratch buffers. Packing a block may briefly hold both copies. A smaller live payload at token 32 can coincide with a peak in allocated bytes.

### The query that fills the buffer

Consider the transition from 31 to 32 tokens with $R=G=32$. Which representation scores the current query? [KIVI, Algorithm 1](https://arxiv.org/pdf/2402.02750v2#page=12), packs first. In the ordinary Llama attention path, [lines 121–144](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py) score the full key buffer before packing. Lines 165–187 also compute the value product before evicting the oldest full value.

Construct a query that selects one key coordinate with gain one after scaling. That coordinate has 30 zeros, one 1 and a final $0.49$. In one output channel set the last value to 1 and all others to zero. The output is the attention weight on the last position.

```python
from math import exp

def last_weight(t):
    return exp(t) / (30 + exp(1) + exp(t))

print(last_weight(.49), last_weight(1 / 3))
```

The score-first path yields $0.04752$. Packing first replaces $0.49$ by $1/3$, giving $0.04091$. The two paths can leave identical persisted bytes. A test that checks only the next cache misses the discrepancy.

Trace both outputs and cache contents across $R-1,R,R+1$ with fixed inputs. Repeat after prefill at each length. For multi-token updates, check how a chunk crossing a boundary gets split. A test for equality with $R$ can miss an oversized buffer entirely. In this code the value eviction path explicitly expects exactly one excess token. Treat a chunked implementation as a separate algorithm until its transitions agree.

### KVQuant moves the positional rotation

Write an unrotated key as $k_t$ and its position-dependent rotation as $R_t$. Let $Q$ include decoding. Two legal cache paths feed different vectors to the attention product.

$$\hat k_t^{\mathrm{pre}}=R_tQ(k_t),\qquad \hat k_t^{\mathrm{post}}=Q(R_tk_t).$$

Take $(9,1)$ and a rotation with cosine $0.8$ and sine $0.6$. Use a symmetric grid with codes from $-3$ to $3$ and step equal to the pair's maximum absolute value divided by three. The first path rounds to $(9,0)$ and rotates to $(7.2,5.4)$. The second rotates to $(6.6,6.2)$ and rounds to $(6.6,6.6)$. A query along the first axis favors the second path. This example isolates noncommutation with one grid rule. The useful axis for fitting ranges across positions is a separate question.

[KVQuant, Figure 2 and §§3.1–3.2](https://arxiv.org/pdf/2401.18079v6#page=4), finds more consistent outlier channels in unrotated keys. It stores those keys and fuses rotation into the read after decoding. [KIVI’s Llama path, lines 96–103](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py), rotates incoming keys before storage.

A pre-rotation cache needs the original position for every read. With paged attention, a slot index can change after compaction while the token position stays fixed. Permute physical pages and their lookup table together. If logits move appreciably, inspect the source of the rotary indices before changing the codebook.

### Offline key ranges and online value ranges

KVQuant moves the key range decision into calibration. Each incoming key can immediately use fixed channel statistics. Values use online token statistics. This removes the wait for a complete key group and exposes keys to range drift on new traffic.

Its nonuniform format fits a small table to normalized samples $u_i$, with sensitivity weights $w_i$ favoring costly errors. A simplified objective for table entries $a_j$ is

$$\min_{a}\sum_i w_i\min_j (u_i-a_j)^2.$$

Fit tables separately for keys and values at each layer. At inference, reuse the table with the appropriate local scale and offset. In the sparse variant, separately store exceptional entries. Charge for their locations, payloads and indexing structures. [KVQuant, §§3.3–3.6](https://arxiv.org/pdf/2401.18079v6#page=5), describes the normalization, outliers and timing of each statistic.

**Test the first-token exception.** Suppose the first token of each sequence stays in FP16. Take one channel over two sequences, $(100,0,1,2)$ and $(60,1,2,3)$. Excluding both first tokens gives range $[0,3]$. Including them gives $[0,100]$. Even an otherwise correct mask applied only during table fitting leaves a very different scale.

The paper excludes these tokens during range calibration. In the uncapped per-channel [simulation path, lines 386–418 and 463–495](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py), percentile thresholds precede the first-token mask. The mask also assumes a stride of 2,048. With variable lengths, construct it from sequence offsets before fitting any statistic. Test the resulting thresholds directly.

### Separate local error from decoder feedback

Run four conditions on identical visible histories. Use $0$ for original and $1$ for compressed. Let $y_{ij}$ denote the head output under key treatment $i$ and value treatment $j$. Hold $q$ and the quantizers fixed across cells.

| Keys | Values | Difference from baseline |
| --- | --- | --- |
| Original | Original | Zero |
| Packed | Original | $V\Delta p$ |
| Original | Packed | $\Delta Vp$ |
| Packed | Packed | $V\Delta p+\Delta Vp+\Delta V\Delta p$ |

The vector contrast $y_{11}-y_{10}-y_{01}+y_{00}$ isolates $\Delta V\Delta p$ exactly. If the value perturbation is constant over positions, this interaction vanishes because attention weights sum to one. Compute the contrast before taking norms. Subtracting four norms estimates a different quantity.

Now replay the same token IDs through every layer with live cache updates. Queries and hidden states may diverge even under teacher forcing. Log paired next-token losses by position, distance to the relevant evidence and position modulo $R$. A periodic spike suggests inspecting the transition trace. A gap growing with distance warrants checking rotary positions and retrieval behavior on matched prompts.

Finally enable independent generation under a fixed stopping policy. Track answer quality, resident bytes, peak bytes and time per generated token at the intended concurrency. Keep the weight format and attention backend fixed where possible. If a compressed path needs a different backend, benchmark the original cache on both backends when supported. This separates a change in representation from the cost of executing it.

## Future work

### Does the age of an error matter?

KIVI gives recent values a precision advantage. KVQuant protects the first token. Both policies can help even if age carries no information beyond how much attention a position receives. A competing explanation is that an early error changes later hidden states, making it disproportionately costly even at matched attention mass. The local identity for $\Delta y$ leaves that feedback out.

Build prompts with the same fact inserted at several distances from a retrieval query. Counterbalance absolute position by varying a neutral prefix and keep the question and distractors fixed. Draw a second set with repeated mentions of the fact. Save reference attention, value residuals $v_t-y$, and which mentions the decoder actually uses, estimated by removing each mention on an independent diagnostic split.

Spend the same number of full-precision slots on recent positions, early positions, random positions or positions selected by a predictor trained on earlier queries. Compare first with a fixed background grid. Repacking groups after moving a protected slot changes other tokens' errors, so run regrouping separately. Charge selection metadata and the predictor's working state against capacity.

Measure the immediate perturbation using reference queries, then the loss at the final answer under live prefix replay. If matched local effects predict final loss regardless of age, the feedback hypothesis weakens. If early perturbations still dominate, repeat with downstream cache entries restored from the reference after each affected layer. A disappearing excess would localize the effect to propagation. Include long prompts where the predictor has seen no relevant query until the end. Those prompts test whether the proposed selection rule has access to useful evidence in time.

### Can range drift be fixed without rewriting history?

Offline key scales avoid the wait for complete groups. A cache may nevertheless move from prose to code and then to a numerical table in a single request. Should the writer change scales midstream? Two failures can look alike. A few extreme entries may exceed an otherwise well-chosen range, or the entire channel distribution may have moved.

Start with KVQuant's per-channel calibration. For each incoming page log the fraction outside the fitted range, the median absolute deviation and query-weighted key error. Compare three writers under a common byte limit. Keep fixed scales with a sparse exception budget, fit fresh scales to each completed page, or select one of a small number of offline scale vectors from a running summary of past tokens. The third writer records a table index per page. Earlier pages retain their original indices. Count the tables, temporary full pages and any forced synchronization.

Use paired streams with the same content in different orders. Mark transitions independently of activation statistics. Test sudden changes, gradual drift and stationary heavy tails. Measure loss around transitions and retrieval of facts written before a transition. Inspect both the first affected token and steady state, since a causal selector can lag a page.

If sparse exceptions recover accuracy whenever clipping counts spike, the evidence for changing scales is weak. If the median shifts and page-specific ranges improve distant retrieval at matched clipping rates, model the residual difference through in-range rounding error. Compare measured read latency as well. Extra indirection can make a numerically successful policy unusable at long context.
