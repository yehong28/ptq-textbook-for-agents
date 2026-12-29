# KVSink: Understanding and Enhancing the Preservation of Attention Sinks in KV Cache Quantization for LLMs

- **Authors:** Zunhai Su; Kehong Yuan (corresponding)
- **Affiliation:** Shenzhen International Graduate School, Tsinghua University
- **Venue / date / id (as printed):** "Published as a conference paper at COLM 2025"; arXiv:2508.04257v1 [cs.CL], 6 Aug 2025
- **Source file:** `ptq/inbox/pdf/KVSink.pdf`, read via page-marked `ptq/inbox/text/KVSink.txt`
- **Title check:** page 1 title matches the filename.

## Read coverage

- 27 PDF pages, all read: main text p.1-10, references p.10-13, Appendices A-G p.14-27.
- Figures are plots/heatmaps; the text extraction gives only axis ticks, titles and captions. Curve values in Fig. 9 and all heatmaps (Figs. 4-7, 11-23) were NOT readable, apart from three PPL labels printed in one Fig. 9 panel. Anything below about figure content comes from captions and the prose that describes them.
- Tables 1-4 extracted as one cell per line; I reassembled them by column order. Table 1, 2, 3 reassemble cleanly (Table 1 cross-checks against the percentages quoted in the prose). Table 4 row-to-cell assignment is inferred (see Compute cost).

## Scope warning for the sprint

This is **KV-cache (activation) quantization**, not weight PTQ. There is no GPTQ-style layer-wise reconstruction, no Hessian, and no weight calibration. Relevance to the sprint: (a) a 2/3/4-bit error table, (b) a clean demonstration that static calibration statistics are contaminated by a handful of tokens, (c) a cross-layer account of massive activations.

## Core problem

KV-cache quantizers (KVQuant, SKVQ, etc.) keep the KVs of the first few tokens at full precision ("Preserve-First-N", PFN) to protect attention sinks. The paper says (p.2) this is (1) not mechanistically understood, (2) not analysed in terms of its interaction with quantization schemes, (3) insufficient because sinks also appear at non-initial positions (e.g. tokens 0 and 14 in LLaMA2-7B for an MMLU prompt, Fig. 1a, p.2). Detecting sinks from attention scores is called impractical: dynamic overhead, and FlashAttention kernels do not expose scores (Sec. 4.3, p.8).

## Mathematics

Decoder block (Eqs. 1-4, p.3-4), pre-norm LLaMA:

$$H^{l\prime} = O^l + H^{l-1},\quad O^l = \mathrm{MHSA}(\mathrm{LN}_{mhsa}(H^{l-1}))$$
$$H^l = \big(\sigma(\mathrm{LN}_{ffn}(H^{l\prime})W_g)\odot \mathrm{LN}_{ffn}(H^{l\prime})W_u\big)W_d + H^{l\prime}$$
$$A^{l,k}=\mathrm{Softmax}\Big(\tfrac{Q^{l,k}K^{l,k\top}}{\sqrt{d_k}}+M\Big),\quad O^l=\mathrm{Concat}_k(A^{l,k}V^{l,k})W_O^l$$

Four activation sites tracked (Eqs. 7-8, p.4): $X^l_{d\_in}=\sigma(\cdot W_g)\odot(\cdot W_u)$, $X^l_{d\_out}=X^l_{d\_in}W_d$, $H^{l\prime}$, and $H^l = X^l_{d\_out}+H^{l\prime}$ ("stable outliers" live in $H^l$).

**Five-stage cross-layer story (Sec. 3.1, p.5, Fig. 4; LLaMA2-7B layers: initial 0, emergence 1, stabilization 2-29, dissipation 30, final 31).**
- Emergence: outlier appears in $X_{d\_in}$, propagates through $W_d$ to $X_{d\_out}$, and enters $H^l$ via the residual add.
- Stabilization: $H^{l\prime}, H^l$ keep the outlier; $X_{d\_in}, X_{d\_out}$ are small, i.e. FFN and MHSA write almost nothing at sink tokens.
- Dissipation: outliers reappear in $X_{d\_in}$; $X_{d\_out}$ has "similar magnitudes but opposite signs" at the same positions, so the residual sum cancels them.

This is a purely empirical description; no derivation is given.

**How MHSA does a near-no-op (Sec. 3.2, p.5-6).** Two mechanisms: (i) *QKV suppression*: Q, K, V of sink tokens have much smaller L2 norms than other tokens (Fig. 2 p.2, Fig. 5b/c/e p.6); (ii) *high cosine similarity* between non-sink queries and sink keys, so attention scores on sinks are still large (Fig. 5a). Large score times small value gives a small attention output (Fig. 5f).

**Attention-bias decomposition (Eq. 9, p.7).**

$$\mathrm{Attention}(Q,K,V)_t=\sum_{i\le t}p^t_i v_i=\sum_{i\notin S}p^t_i v_i+\sum_{i\in S}p^t_i v_i$$

Derivation step: since $p^t_i\approx$ const and large for $i\in S$ across query positions $t$, and $v_i$ is fixed, the second term is approximately $t$-independent, i.e. a per-head bias vector $b^{l,k}$. Evidence: average cosine similarity of $\sum_{i\in S}p^t_iv_i$ across tokens is about 1.0 for almost every head in layers 2-30 of LLaMA2-7B (Fig. 6a, p.7; lower values, 0.5-0.9, appear only in the first two and the last row of the heatmap). Example heads: 0.9998 (L3 H15), 0.9997 (L15 H15), 0.9987 (L30 H15), 0.9998 (L3 H30), 0.9998 (L15 H30), 0.9997 (L30 H30) (Fig. 6b, p.7).

Consequence for quantization: error on $k_i, v_i$ for $i\in S$ perturbs a bias that is added to *every* subsequent token's attention output in *every* sink-using head, so the error is systematic rather than averaging out.

**Quantizer (App. C, Eqs. 10-13, p.15).** Asymmetric uniform integer:

$$Q(X)=\mathrm{clamp}\big(\lfloor X/s\rceil+z,0,2^n-1\big),\quad X'=s\,(Q(X)-z),\quad s=\frac{\mathrm{clipped\_max}(X)-\mathrm{clipped\_min}(X)}{2^n-1},\quad z=-\lfloor \mathrm{clipped\_min}(X)/s\rceil$$

Range/precision trade-off: a group containing both a suppressed (tiny-norm) sink vector and normal vectors, or static ranges calibrated with sinks included, gives a badly matched $s$ (Sec. 4.1 p.6, App. C p.16).

## Algorithm (App. G, Algorithm 1, p.18; Sec. 4.3, p.8)

Offline, per model: emergence layer $l_E$ and one outlier channel $c$ (Table 3).

```
S_sink = {}
for l = 1..L:                       # prefill only
    X = LN_mhsa(H[l-1])
    Q,K,V = X W_Q, X W_K, X W_V
    K[tokens not in S_sink] = quantize(K[...])
    V[tokens not in S_sink] = quantize(V[...])
    H' = Attention(Q, K_quant, V_quant) W_O + H[l-1]
    H[l] = FFN(LN_ffn(H')) + H'
    if l == l_E:
        S_sink = indices i of Top-k_i |H[l][i, c]|     # single channel c, k = preservation budget
return H[L]
```

Sink tokens' KVs stay FP16 for layers after $l_E$; under static quantization sinks are also excluded from calibration (p.17). Four efficiency arguments (p.8): top-k on a sparse huge-magnitude signal; done once; one pre-identified channel; prefill only.

**Table 3 (p.16), emergence layer and stable-outlier channels:** LLaMA2-7B: 32 layers, layer 1, hidden 4096, ch 2533, 1415. LLaMA2-13B: 40, layer 3, 5120, ch 4743, 2100. Mistral-7B: 32, layer 1, 4096, ch 2070, 3398. LLaMA3-8B: 32, layer 1, 4096, ch 788, 1384, 4062. LLaMA3.1-8B-instruct: same as LLaMA3-8B. LLaMA3.2-1B: 16, layer 1, 2048, ch 400, 698, 2029, 1159. LLaMA3.2-3B: 28, layer 1, 3072, ch 588, 1016, 3046, 1731.

## Empirical numbers

### Table 1 (p.6): RTN MSE x100, LLaMA2-7B, group size 16, global min-max for static

| | PT Key overall | PT Key w/o sink | PT Key w/ sink | PT Val overall | PT Val w/o | PT Val w/ | PC Key overall | PC Key w/o | PC Key w/ |
|---|---|---|---|---|---|---|---|---|---|
| Dynamic 4b | 1.30 | 1.38 | 0.07 | 0.10 | 0.11 | 0.01 | 0.28 | 0.26 | 0.31 |
| Dynamic 3b | 9.00 | 9.57 | 0.50 | 0.68 | 0.72 | 0.08 | 2.03 | 1.78 | 2.30 |
| Dynamic 2b | 27.58 | 29.32 | 1.37 | 2.53 | 2.68 | 0.23 | 7.05 | 6.52 | 7.58 |
| Static 4b | 86.73 | 16.39 | - | 9.75 | 3.10 | - | 9.02 | 5.17 | - |
| Static 3b | 89.60 | 20.41 | - | 10.09 | 3.45 | - | 10.24 | 8.26 | - |
| Static 2b | 107.36 | 46.14 | - | 11.30 | 6.35 | - | 15.83 | 11.44 | - |

(PT = per-token, PC = per-channel. For dynamic, "w/o" / "w/" = groups excluding / containing sink tokens. For static, "w/o" = sinks excluded from both calibration and quantization.)

Prose claims (p.7), all consistent with the table: static per-token error drops "up to 81.1%" for Keys and "68.2%" for Values (both are the 4-bit row); per-channel dynamic Key groups with sinks have 16.3% to 29.2% more error; per-channel static Key drops "up to 42.7%" (4-bit).

### Figure 9 (p.9): KVSink vs PFN, WikiText-2 PPL, RTN INT2/INT4, group size 128, preserved tokens in {0,5,10,15,20}

Panels: LLaMA2-7B, Mistral-7B, LLaMA2-7B-chat, LLaMA2-70B; 4-bit and 2-bit; three schemes (per-token K&V static; per-token K&V dynamic; per-channel K + per-token V static). Curve values not extractable. Only printed labels: LLaMA2-70B 4-bit per-token static panel shows "PPL 5.8", "PPL 59.5", "PPL 169.0". Prose (p.9): KVSink with 5 tokens gives "a PPL reduction of 163.2, with only a marginal increase of 2.5 in PPL compared to the FP16 baseline"; PFN "exhibits the PPL of 59.5". KVSink "outperforms PFN in almost all cases"; 5 sink tokens "sufficient in most cases".

**Internal inconsistency:** if 169.0 is the no-preservation PPL and 5.8 the FP16 PPL, a reduction of 163.2 lands exactly on 5.8, not on FP16 + 2.5. The three figures cannot all be right as I read them; the panel would need to be inspected visually.

### Table 2 (p.9): KVSink-5 on 2-bit KVQuant, PPL

| Method | Wiki L2-7B | Wiki L2-13B | Wiki L3-8B | Wiki L3.1-8B-Inst | C4 L2-7B | C4 L2-13B | C4 L3-8B | C4 L3.1-8B-Inst | KV avg bits |
|---|---|---|---|---|---|---|---|---|---|
| 16-bit | 5.12 | 4.57 | 5.75 | 6.75 | 6.63 | 6.05 | 7.37 | 8.03 | 16 |
| KVQuant | 7.46 | 16.26 | 7.31 | 9.75 | 9.46 | 26.29 | 8.53 | 10.43 | 2-2.02 |
| + KVSink-5 | 6.52 | 5.10 | 6.77 | 8.83 | 7.93 | 6.47 | 7.74 | 9.57 | |
| KVQuant-0.1% | 5.73 | 5.00 | 6.84 | 8.80 | 7.11 | 6.39 | 8.06 | 9.25 | 2.04-2.06 |
| + KVSink-5 | 5.60 | 4.85 | 6.56 | 8.25 | 7.10 | 6.28 | 7.87 | 8.80 | |
| KVQuant-0.5% | 5.62 | 4.86 | 6.51 | 7.91 | 7.11 | 6.24 | 7.87 | 8.71 | 2.16-2.19 |
| + KVSink-5 | 5.54 | 4.76 | 6.34 | 7.69 | 6.95 | 6.22 | 7.81 | 8.65 | |
| KVQuant-1% | 5.53 | 4.80 | 6.37 | 7.58 | 6.94 | 6.23 | 7.82 | 8.53 | 2.32-2.35 |
| + KVSink-5 | 5.44 | 4.71 | 6.22 | 7.47 | 6.81 | 6.19 | 7.78 | 8.50 | |

The avg-bits column is printed once per pair; whether the range covers the extra FP16 sink tokens is not stated. Biggest effect: no-outlier KVQuant on LLaMA2-13B, 16.26 to 5.10 (Wiki) and 26.29 to 6.47 (C4). Gains shrink monotonically as more FP16 numerical outliers are kept.

**Overclaim check:** p.10 says with 0.1% outliers "+KVSink is maintained or even exceeds that of the 0.5%". From the table that holds for LLaMA2-7B (5.60 vs 5.62; C4 7.10 vs 7.11), LLaMA2-13B Wiki (4.85 vs 4.86) and LLaMA3-8B C4 (7.87 = 7.87), but not for LLaMA3-8B Wiki (6.56 vs 6.51), LLaMA3.1-8B-Inst (8.25 vs 7.91; 8.80 vs 8.71) or LLaMA2-13B C4 (6.28 vs 6.24).

## Calibration setup and sensitivity

- The paper never states calibration dataset, sample count, or sequence length for its static RTN experiments (Table 1, Fig. 9). Only "global min-max" (Table 1 caption) and "a few batches of calibration data" generically (App. C, p.16). KVQuant's calibration settings are not restated. PPL evaluation sequence length is not stated; the efficiency test uses 4K-token segments (App. F, p.17).
- Calibration-sensitivity evidence is indirect but strong: *which tokens are in the calibration statistics* dominates static error. Removing sinks from calibration + quantization cuts static per-token Key MSE 86.73 to 16.39 at 4 bits (Table 1). KVQuant already drops the first token from calibration (p.9); KVSink extends that to all detected sinks (p.17).
- Input-independence claim: emergence layer and outlier channels do not change across two prompts (App. D p.16; Figs. 12, 13, 17). Evidence base is two prompts on LLaMA2-7B, one prompt on the other models.

## 2 vs 3 vs 4 bits

Derived from Table 1 [my arithmetic, not in the paper]:

| Static, relative MSE reduction from excluding sinks | 4b | 3b | 2b |
|---|---|---|---|
| Per-token Key | 81.1% | 77.2% | 57.0% |
| Per-token Value | 68.2% | 65.8% | 43.8% |
| Per-channel Key | 42.7% | 19.3% | 27.7% |

- The relative sink penalty is **largest at 4 bits and smallest at 2 bits** for per-token static: at 2 bits the intrinsic rounding error of normal tokens catches up with the range-inflation error. Static per-token Key error with sinks is nearly flat in bit-width (86.73 / 89.60 / 107.36), i.e. it is range-dominated, not resolution-dominated. The paper does not comment on this.
- Per-channel static is non-monotone (3-bit benefits least). Not discussed.
- Dynamic per-token: sink-token groups have ~20x *lower* MSE than normal groups (0.07 vs 1.38 at 4b; 1.37 vs 29.32 at 2b) because their norms are tiny; so absolute MSE on sinks is small while functional damage is large. MSE is therefore a poor proxy for sink damage, which the paper does not say explicitly.
- Dynamic per-channel Key: with-sink penalty 19.2% (4b), 29.2% (3b), 16.3% (2b) [my arithmetic; range matches the paper's 16.3-29.2%].
- Fig. 7 (p.7): attention scores and bias at 16/8/4/3/2 bits, static per-token, group 16, layer 3 head 15; caption/prose say disruption grows as bits drop. Colour-bar ranges of the bias panel go from about ±0.04 (16/8-bit) to 0-0.04 (4-bit), 0.02-0.12 (3-bit), ±0.10 (2-bit), consistent with the bias being rescaled/shifted, but heatmap content was not readable.
- End-to-end: PPL only at 2 and 4 bits (Fig. 9) and 2 bits (Table 2). **No 3-bit PPL anywhere.**

## Cross-layer / error propagation

- The main cross-layer content is about activations, not quantization error: a write-hold-erase life cycle of massive activations across depth, with the write and erase done by single FFN down-projections of "similar magnitudes but opposite signs" (p.5).
- Propagation of quantization error is argued through the bias term of Eq. 9: sink KV error is injected into every later token in every stabilization-stage layer (2-29 of 32 in LLaMA2-7B), so it is coherent across tokens and repeated across layers. No measurement of per-layer error accumulation is given.
- Static calibration propagates sink influence "across all quantization groups" (p.7), a cross-token rather than cross-layer effect.
- Model differences (App. D, p.16): LLaMA3 series dissipates in the final layer with no separate final stage (LLaMA3-8B: stabilization 2-30, dissipation 31, Fig. 15; LLaMA3.2-3B: 2-26, 27, Fig. 16); Mistral's dissipation spans multiple layers; LLaMA2-13B: initial 0-2, emergence 3, stabilization 4-37, dissipation 38, final 39 (Fig. 14).

## Compute cost (App. F, Table 4, p.17)

4 x A100 80GB, WikiText-2, 4K-token inputs. Prefill latency in ms; KV memory in MB, theoretical at 2 bits. Cell-to-row mapping below is my reconstruction from the flattened table.

| Model | Prefill (ms) | +KVSink-1 / -5 / -20 (ms) | KV cache (MB) | +KVSink-1 / -5 / -20 (MB) |
|---|---|---|---|---|
| LLaMA2-7B | 676.78 | 0.04 / 0.04 / 0.05 | 256 | 0.5 / 2.5 / 10 |
| LLaMA2-13B | 1090.70 | 0.04 / 0.05 / 0.05 | 400 | 0.78 / 3.91 / 15.63 |
| LLaMA2-70B | 4481.05 | 0.04 / 0.05 / 0.05 | 160 | 0.31 / 1.56 / 6.25 |
| Mistral-7B | 686.32 | 0.04 / 0.05 / 0.05 | 64 | 0.13 / 0.63 / 2.5 |
| LLaMA3-8B | 707.95 | 0.04 / 0.05 / 0.05 | 64 | 0.13 / 0.63 / 2.5 |
| LLaMA3.2-3B | 430.74 | 0.04 / 0.05 / 0.05 | 56 | 0.11 / 0.55 / 2.19 |

Sanity check [my arithmetic]: LLaMA2-7B, 32 layers x 2 x 4096 dims x 4096 tokens x 2 bits = 256 MiB, and one FP16 token = 0.5 MiB, so the "+" column is the gross FP16 storage of the preserved tokens. KVSink-20 on LLaMA2-7B therefore adds about 3.9% at 4K context, falling with longer context.

## Hidden assumptions and implementation tricks

- Sinks are assumed to coincide with massive-activation tokens; detection is a top-k over one channel at one layer. k is a fixed budget, not a threshold, so with fewer than k true sinks it preserves arbitrary non-sink tokens, and with more it misses some.
- "the initial input sequence is typically sufficiently long to capture all attention sinks" (p.8): sinks first appearing during decoding are never detected.
- Algorithm 1 as written quantizes all tokens, sinks included, at layers up to and including $l_E$ ($S_{sink}$ is empty until the end of that layer). Harmless for LLaMA2-7B if sinks are absent in layers 0-1 (Fig. 18 caption: sinks occur "in layers beyond layer 0 and 1"), but for LLaMA2-13B that is layers 0-3. Not discussed.
- Algorithm 1 uses the quantized K/V inside the prefill attention itself.
- Group size differs between analysis (16; Table 1, Fig. 7) and PPL experiments (128; p.9).
- Table 3 lists no entry for LLaMA2-70B or LLaMA2-7B-chat although both are evaluated in Fig. 9 (and 70B in Table 4); it lists LLaMA3.2-1B, which is not evaluated.
- Outlier channels quoted as model-fixed, following Sun et al. 2024 and An et al. 2025 (p.8).

## Buried in appendices

- App. E (p.16-17): in the **final layer**, sink tokens' Queries and Values have *unusually large* norms, the opposite of suppression (visible in Fig. 18 axes: layer 31 query scale up to 35, value up to 25, vs. about 17.5 and 5-10 earlier). The authors say this is unexplored and hypothesise "inherent differences among various sink tokens".
- App. D (p.16): stage layout is model-family specific (see above); the detection layer is 3 for LLaMA2-13B, 1 for all others listed.
- Fig. 17 (p.21): down_proj-input outlier channels differ from residual-stream channels (LLaMA2-7B: 7890, 10411, 3721, 7006 in the 11008-dim FFN space vs 2533, 1415 in the residual); LLaMA2-13B and the LLaMA3 family show sinks only at token 0 for prompt 1, whereas LLaMA2-7B shows 0 and 14 and Mistral-7B 0 and 15. So the "sinks beyond the first token" motivation applies to some models only, for that prompt.
- Fig. 20/21 (p.24-25): with prompt 2 the LLaMA2-7B sinks are tokens 0 and 4.
- App. B (p.14-15): compact taxonomy of KV quantizers: per-channel Key (KVQuant, KIVI) vs per-token mixed precision (SKVQ, RotateKV, MiKV, ZipCache).
- Text slip: App. E says inputs are "detailed in Section 4"; the prompts are in App. D. Figure 15 is not cited in the appendix prose.

## Contradictions with other work stated by the paper

- Against PFN in KVQuant (Hooper et al.) and SKVQ (Duanmu et al.): static first-N preservation misses non-initial sinks (p.2, p.8); KVQuant "only excludes the first token" (p.9).
- Against attention-score-based salient-token methods (implicitly MiKV, ZipCache): scores are costly and unavailable under FlashAttention (p.8).
- Presented as agreement, not contradiction: the no-op view of Bondarenko et al. 2023, reached "from a novel angle" (p.6); implicit bias view of Sun et al. 2024 / Gu et al. 2024 (p.7).

## Limitations and open questions

- No limitations section. PPL only (WikiText-2, C4); no downstream or long-context task, no generation-phase test, no 3-bit PPL, no seeds or variance.
- Calibration set, size and length unspecified, so the static results are not reproducible from the text.
- Mechanism evidence is visual, from two prompts; no statistics over a corpus on how often non-initial sinks occur or how many there are, which is exactly what sets the right k.
- Dissipation by an equal-and-opposite FFN write is asserted from plots; not quantified.
- Open: why per-channel static gains are non-monotone in bit-width; whether final-layer sink tokens (large Q/V norms) need different treatment; whether the same sink-exclusion logic matters for *weight*-PTQ calibration, where the same massive-activation tokens enter the layer-input Hessian. [FROM MEMORY] IntactKV (Liu et al. 2024b, cited on p.2) is the closest weight-quantization counterpart, keeping pivot-token KVs lossless.
