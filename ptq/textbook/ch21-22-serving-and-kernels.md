# Chapters 21–22. From a packed weight to a served token

A team replaces a half-precision model with four-bit weights. The checkpoint fits on one GPU. The first user sees tokens arrive much faster. The same server under load gains little, and a long prompt can take longer to process. Which result should guide the deployment?

All three can be correct. To understand why, follow the bytes from the stored weight through the multiplication, then follow one request through the scheduler. **The useful unit of comparison changes at each boundary.** A format occupies bytes. A kernel transforms a specific shape. A server completes requests under a latency and quality constraint.

This chapter assumes the code-and-scale notation of [Chapter 1](ch01-quantization-foundations.md) and the attention mechanics of [Chapters 19–20](ch19-20-activation-and-kv-cache.md). The numerical examples are constructed unless attributed to a paper. The [CPU checks](../research_notes/check_serving_chapter.py) reproduce the worked arithmetic. The [primary reading notes](../research_notes/fast_systems/README.md) record the versions and limits of individual comparisons.

## Chapter 21. What executes inside a quantized linear layer?

### 21.1 A representation has three sizes

Let $X$ have shape $M\times K$, $W$ have shape $N\times K$, and $Y=XW^\top$. Each output is a sum of $K$ products. A decode step with one active sequence often gives $M=1$. In prefill a batch of eight prompts, each with 512 valid tokens, could supply $M=4096$ to a dense projection. Padding, chunking and expert routing can change that number. Read the dimensions that reach the kernel.

Suppose the exporter writes four-bit codes and one 16-bit scale per group of $g=128$ input columns within each output row. When $g$ divides $K$ and there is no other metadata, the stored rate is

$$
b_W=4+\frac{16}{128}=4.125\ \text{bits per weight}.
$$

There are three different sizes to measure.

1. **Serialized bytes** include every code, scale, zero point, permutation, codebook, sparse index and alignment gap in the exported file. A shared table belongs in the total once.
2. **Resident bytes** include the device layout after loading. Some runtimes transpose or interleave codes and may keep the original buffer during conversion. A four-bit zero point can occupy a full byte. Check peak loading memory separately from steady state.
3. **Transferred bytes** refer to a time interval and a memory boundary. A cached tile may require no new HBM read. Multiple thread blocks can reload the same tile. A temporary tensor can cost both a write and a read even if its allocation is immediately reused.

For a concrete example, [QServe, p. 5, Eqs. 4–5](https://arxiv.org/pdf/2405.04532v3#page=5) describes unsigned four-bit weights, group scales at eight bits, group zero points at four bits and a floating-point 16-bit scale per output channel. Under tight packing and $g=128$, an illustrative $1024\times4096$ matrix needs

$$
\underbrace{2{,}097{,}152}_{\text{codes}}
+\underbrace{32{,}768}_{\text{group scales}}
+\underbrace{16{,}384}_{\text{zero points}}
+\underbrace{2{,}048}_{\text{row scales}}
=2{,}148{,}352\ \text{bytes}.
$$

That is 4.09765625 bits per original weight. Storing each zero point in its own byte adds 16,384 bytes. This is a calculation from the mathematical representation. Inspect the loaded layout before using it to predict device traffic.

The same distinction matters for ternary formats. Two independent ternary symbols span nine states. Their state capacity is $\log_2 9\approx3.17$ bits. Reserving two two-bit slots and two FP16 scales per group of 128 costs 4.25 bits per weight. The [file round trip](../research_opportunities/storage/round_trip.py) writes and reads every code and scale for the same matrix shape. It checks exactly 2,228,224 bytes under the [declared layout](../research_opportunities/storage/README.md). This difference changes the fair baseline from a low-rate binary scheme to a format with a roughly four-bit storage budget.

### 21.2 Derive the batch crossover before benchmarking

Assume a cold weight matrix, one read of each input, one write of each output, no output read, and a fused implementation with no external workspace traffic. Let $s_W,s_X,s_Y$ be **bytes** per scalar including amortized metadata. Count a multiply-add as two operations. The ideal traffic $D$ and dense arithmetic $F$ are

$$
D=KNs_W+M(Ks_X+Ns_Y),\qquad F=2MKN.
$$

With bandwidth $B$ in bytes/s and compute rate $P$ in operations/s, the optimistic roofline time is

$$
t_{\rm roof}=\max\left(\frac{D}{B},\frac{F}{P}\right).
$$

This expression assumes the bandwidth and compute demands can overlap. It omits scale processing, unpacking, indexing, synchronization and launch delays. It is a model of a stated memory boundary. If the measured run starts with most weights already in cache, its HBM traffic can fall below the assumed cold-read value. If the kernel uses integer dot products, use a compute ceiling for that implementation and operation convention.

The arithmetic intensity is $I=F/D$. The crossover occurs at $I=P/B=\rho$. Collect the terms containing $M$ to get

$$
M_\star=\frac{\rho KNs_W}{2KN-\rho(Ks_X+Ns_Y)}.
$$

If the denominator is zero or negative, no finite $M$ reaches the compute side in this model. Activation and output traffic alone keep the limiting intensity at or below $\rho$. For sufficiently small $M$, weight reads dominate and $I\approx2M/s_W$. This approximation explains the central effect of batching. Extra rows reuse the same weights while doing more arithmetic. Smaller weights also increase intensity, so the compressed kernel can encounter its compute limit **earlier**.

#### Worked case A. A square projection

Take $K=N=4096$, $s_X=s_Y=2$, and compare FP16 weights against tightly packed W4A16 with a 16-bit scale per group of 128. Use the illustrative rates $P=3.0\times10^{14}$ and $B=1.5\times10^{12}$ from the memory-hierarchy discussion in [FLUTE v4](https://arxiv.org/html/2407.10960v4). These rounded constants give 200 operations per byte. They serve as exercise inputs, and should be replaced with measured sustainable rates for a particular machine.

The weights shrink from 32 MiB to 8.25 MiB. The crossover shifts from $M_\star=221.65$ to $57.14$. The table uses a common FP16 multiplication rate, as if unpacking to FP16 were free. Each ratio compares two modeled times. It provides no guaranteed bound on a ratio of observed runtimes.

| Active rows $M$ | FP16 µs | W4A16 µs | Modeled ratio | W4 arithmetic intensity |
|---:|---:|---:|---:|---:|
| 1 | 22.381 | 5.778 | 3.873× | 3.871 |
| 16 | 22.544 | 5.942 | 3.794× | 60.235 |
| 64 | 23.069 | 7.158 | 3.223× | 221.405 |
| 128 | 23.768 | 14.317 | 1.660× | 399.610 |
| 256 | 28.633 | 28.633 | 1.000× | 668.735 |
| 1,024 | 114.532 | 114.532 | 1.000× | 1,351.258 |

At 64 rows the compressed case already reaches the common compute ceiling, while FP16 remains bandwidth-limited. At 256 rows both cases reach that ceiling. An implementation can lose to FP16 here if unpacking consumes execution resources without saving time on the critical path.

Now change a single assumption. Expand the packed matrix to a full FP16 temporary in device memory before calling a standard GEMM, and assume that temporary crosses the same boundary once in each direction. Cold traffic attributable to weights becomes $8.25+32+32=72.25$ MiB. The compressed file has not changed. The one-row operation now moves more weight data than the original. This is why a comparison between a fused kernel and a framework that materializes a temporary measures a major implementation choice.

### 21.3 Follow one weight tile

In a fused weight-only kernel, a typical iteration performs the following work.

1. Queue a load of the next packed weight tile and its scales while the current tile is in use.
2. Map the current packed words into the lane layout expected by the compute instructions. Extract the code fields and apply any shift and scale needed to recover a local fragment.
3. Multiply the activation fragment by this fragment. Keep partial outputs in registers while reducing across $K$.
4. Apply remaining output corrections and write the completed tile. If several thread blocks split the reduction axis, account for the partial-result combination.

Each step has a different failure mode. The next tile can arrive late. Dequantization can occupy enough registers to reduce the number of resident warps. Scattered shared-memory accesses can serialize. Splitting the reduction can keep more processors busy on a narrow matrix, at the cost of another reduction.

[MARLIN v1 §3.4](https://arxiv.org/html/2408.11743v1) combines offline weight reordering, asynchronous global loads, double buffering of register fragments and a striped partition of work. Its chosen pipeline has depth four. That depth depends on tile size, shared memory and latency hiding in the tested implementation. [QUICK v1 §§2.3–3.1](https://arxiv.org/html/2402.10076v1) focuses on a different bottleneck. A path that writes expanded weights back to shared memory and reloads them for matrix multiplication can induce bank conflicts. Interleaving the packed weights ahead of time lets the dequantized fragments reach the required registers more directly.

**How to distinguish the mechanisms.** Compare two kernels on the same packed values, same activation tensor and same tile dimensions. First toggle reordering and log shared-memory transactions or conflict counters. Then change pipeline depth and log stall cycles and occupancy. If the second change hides delays but reduces occupancy, select by measured latency on the actual shapes. A single utilization percentage cannot distinguish these causes.

#### Group scales change where multiplication can occur

For a group $G$ of input columns and a particular output channel $n$, asymmetric dequantization gives

$$
y_n=\sum_G s_{nG}\left(\sum_{k\in G}x_k q_{nk}-z_{nG}\sum_{k\in G}x_k\right).
$$

A single per-output scale can move outside the entire reduction. A scale that changes across groups generally must be applied before those group partial sums are combined. The zero point introduces an activation sum that can be reused across output channels if group boundaries agree. With symmetric codes $z_{nG}=0$, that term disappears.

[QServe, Fig. 6](https://arxiv.org/pdf/2405.04532v3#page=5) illustrates a different way to organize the arithmetic. A per-channel INT8 representation first uses the protective range $[-119,119]$. A second groupwise stage stores four-bit codes. The group reconstruction targets an INT8 intermediate so the surrounding computation can use an integer path. This places constraints on intermediate ranges as well as on final reconstruction error. Treat the representation, the conversion order and the allowed accumulator range as a single numerical contract.

A simple test for a replacement kernel is to construct groups whose extreme codes occur at each end of a scale transition. Compare the unpacked values, then each group partial output, then the final reduction. Keep edge cases with large zero points and incomplete final tiles. Agreement after a final average can conceal compensating errors. [AXE Appendix B.2](../research_notes/fast_systems/AXE.md) offers a reminder of how much the accumulator constraint and rounding rule can affect quality.

### 21.4 Two kinds of lookup table

A lookup table can decode a compressed weight, or it can return a partial dot product. The inputs and setup costs differ.

**Weight decoding.** In [FLUTE §§3.1–3.3](https://arxiv.org/html/2407.10960v4), a low-bit index selects a value from a table. The recovered fragment must match the register layout of the matrix instructions. Static weights can be rearranged ahead of time. This moves layout work out of the repeated loop. The kernel still needs fast table access and a schedule for reduction. [Chapter 12](ch12-vector-quantization.md) extends this idea to codes that select whole vectors.

**Partial products.** In [T-MAC §3.1](https://arxiv.org/html/2407.00088v2), weights are decomposed into bit planes offline. The online table depends on the current activation group. Consider $g$ activations and unsigned two-bit weights. Define

$$
T_x(m)=\sum_{i=0}^{g-1}x_i\,[(m\gg i)\mathbin{\&}1].
$$

Let $m_0$ and $m_1$ collect the least and most significant bits of all weights in the group. Then $x^\top q=T_x(m_0)+2T_x(m_1)$. For $x=(2,-1,3)$ and $q=(3,0,2)$, the masks are 1 and 5. The entries are 2 and 5, giving $2+2\cdot5=12$, exactly the direct product. The [test suite](../research_notes/check_serving_chapter.py) checks all 64 two-bit weight triples for this input. Signed representations require the appropriate sign-plane coefficient or zero-point correction.

The full table has $2^g$ entries. Increasing $g$ reduces the number of groups and can quickly exhaust fast local storage. Reuse across many output channels helps amortize table creation. Rebuilding it on each new activation remains part of the online cost. A large number of distinct codebooks can likewise make table traffic and occupancy more important than the nominal weight width.

### 21.5 Rotations and exceptional values

For an orthogonal matrix $R$, $(qR)(kR)^\top=qk^\top$. For row vectors $q=(3,4)$ and $k=(2,-1)$ the original score is 2. The normalized two-dimensional Hadamard transform produces $(7,-1)/\sqrt2$ and $(1,3)/\sqrt2$, again giving 2. This equality holds before rounding. A different quantization grid after the transformation is precisely what may change accuracy.

A static transform can sometimes be absorbed into weights. In [QuaRot, p. 6, Eqs. 13–14](https://arxiv.org/pdf/2404.00456v2#page=6), positional operations intervene, so head-wise transforms of queries and keys occur online. Timing only the subsequent low-bit multiplication would omit that work. Compare a precomputed transform, a separate online pass and a fused path when all three are algebraically legal. [FlatQuant §4.3](https://arxiv.org/pdf/2410.09426v4#page=7) reports fused peaks of 2.30× for prefill and 1.76× for decoding at batch 64 on RTX 3090, with 2,048 and 256 tokens respectively. Retain the phase and workload attached to each peak.

An outlier side array introduces a related tradeoff. If a fraction $p$ of the weights receive an additive FP16 residual and a two-byte location while the base code is retained, the extra rate is $32p$ bits per weight before row offsets. At 1%, this contributes 0.32 bits. Whether the kernel benefits depends on the distribution of exceptions. Two layers with the same count can have very different runtimes when one concentrates its exceptions in a small fraction of rows. Benchmark both a random placement and a concentrated placement with the same number of residuals. Report the slowest blocks and the time spent merging their outputs.

### 21.6 When lower activation precision earns its cost

The square-projection example kept the multiply path fixed. Moving from W4A16 to W4A8 introduces another possibility. An implementation may convert a weight tile to INT8, quantize the incoming activation rows, and use an integer dot product with a wider accumulator. The attainable arithmetic rate can change as well as the number of bytes read.

Suppose the incoming activations start in FP16, and a separate operation converts them to INT8. A standalone conversion reads two bytes and writes one per scalar. The GEMM then reads the one-byte result. If every transfer crosses the same boundary, the activation path now moves four bytes per scalar instead of the original two, before scales. Simply substituting $s_X=1$ into §21.2 is justified only when the one-byte input is already available at that boundary. A preceding fused operation that emits quantized activations can change this accounting.

Write $t_A$ for the old GEMM time and $t_B$ for the new one. The speed test is whether the extra conversion, scale handling and synchronization **on the critical path** take less than $t_A-t_B$. A faster GEMM can afford more conversion time on a large prefill where arithmetic dominates. In a small decode step the same conversion can erase its advantage. This is one reason to record token rows alongside the precision label.

[QQQ v3 §4.3](https://arxiv.org/html/2406.09904v3) uses vLLM with continuous batching, paged attention, 1,024 input tokens and 128 output tokens on A100 80 GB hardware. Its Llama-2-13B W4A8 throughput reaches up to 2.24× FP16 but only 1.25× the W4A16 Marlin comparison. At smaller batches the authors report similar performance to weight-only methods. Both baseline and batch determine which arithmetic path looks attractive.

#### Block floating point adds a second precision decision

A block can share a scale even when its individual elements are floating point. A group of 16 FP4 values and one eight-bit scale occupies $16\cdot4+8=72$ bits, or 4.5 bits per value before any tensor-wide scale. Changing a block scale moves several nearby rounding boundaries together. Representability of the scale itself matters. If a proposed scale exceeds the range of its storage type, an optimal calculation in real arithmetic can fail once packed.

[Four Over Six v5 §§3.1–3.2](https://arxiv.org/html/2512.02010v5) illustrates the issue. Moving the largest entry from the FP4 value 6 to 4 requires a scale larger by $6/4$. A scale already at 448 would have to become 672. The method adjusts tensor scaling so that 256 can instead become 384. Its Blackwell implementation keeps the candidate codes, reconstructed values and errors in registers. The authors report less than 15% extra time for the **NVFP4 quantization kernel**. A serving estimate also needs the fraction of the request spent in that kernel.

Mixed-width floating-point channels introduce a scheduling issue as well. [MicroMix v2 §4.4](https://arxiv.org/html/2508.02343v2) varies the mix of four-, six- and eight-bit channels and reports a range of single-kernel results. On RTX 5090, the reported range over TensorRT FP16 is 2.29–3.38×, with a peak of 1.74× over FP8. Preserve the actual channel counts and their order when replaying a layer. Two mixtures with identical average bits can map to different numbers of tiles and incur different padding or reduction work.

## Chapter 22. From kernel timings to a serving decision

### 22.1 One request passes through two workloads

**Prefill** processes the prompt, makes the first next-token distribution available and normally writes keys and values to the cache. It offers many rows for each dense layer. **Decode** then advances active sequences, often by one token each. Each such token must attend to a growing history. The effective row count at one layer can change from thousands in prefill to a handful in decode. Chunked prefill and continuous batching can mix both kinds of work in one scheduling step.

Suppose a client sends a request at $t_0$ and observes output tokens at $t_1,\ldots,t_G$. Define time to first token, per-request time per subsequent output token and total latency by

$$
\mathrm{TTFT}=t_1-t_0,\quad
\mathrm{TPOT}=\frac{t_G-t_1}{G-1},\quad
T=\mathrm{TTFT}+(G-1)\mathrm{TPOT}.
$$

The TPOT expression requires $G>1$. For a one-token answer, report TTFT and leave TPOT undefined. If the transport streams several tokens in a packet, record the tokenizer-level count and the packet timestamp policy. GPU decode time per step, client inter-arrival gaps and server-wide tokens per second measure different intervals.

The identity holds per request. It also holds for **means** if every request has the same $G$ and both metrics use the same request weights. With different answer lengths, the average of $(G-1)\mathrm{TPOT}$ contains a covariance term. Multiplying the average length by the average TPOT can be wrong. Adding separate p95 values has no general justification. Compute end-to-end percentiles from each request’s own timestamps.

Consider two synthetic requests with $G=2$ and $G=101$. Their respective TPOTs are 100 ms and 10 ms. The equal-request mean is 55 ms. The equal-gap mean is $(100+100\cdot10)/101=10.89$ ms. Mean time after the first token is 550 ms. Multiplying 50.5 mean gaps by 55 ms instead would give 2,777.5 ms. A report that gives a single average token latency should say which population was averaged.

#### Check the clock with a measured example

[ResServe v1, Appendix C.5 and Table 9](https://arxiv.org/html/2611.08713v1) fixes 8,192 input tokens and 256 output tokens on one SM100 device per model. Requests arrive at one per second on average with a Poisson process and a client concurrency limit of 32. Three independent server processes each receive 32 warmup and 128 measured requests. The authors average the three process means. Prefix caching is disabled and chunked prefill is enabled.

| Qwen3-8B, NVFP4 | TTFT, ms | TPOT, ms | Reconstructed total, ms | Reported total, ms |
|---|---:|---:|---:|---:|
| W4A4 baseline | 90.90 | 2.940 | 840.600 | 840.48 |
| ResServe, ratio 0 | 91.58 | 3.048 | 868.820 | 868.76 |
| ResServe, ratio 0.25 | 100.82 | 3.061 | 881.375 | 881.35 |

A TPOT printed to three decimal places can contribute up to $255\times0.0005=0.1275$ ms of rounding uncertainty. The small discrepancies fit that scale. Moving from the baseline to ratio 0.25 adds roughly 41 ms of mean latency. About 10 ms occurs before the first token, with the other 31 ms accumulating across the remaining gaps. A precision intervention that visibly affects prefill can still spend most of its request-level overhead in decode.

This workload gives a **fixed-arrival comparison**. To establish sustainable capacity, increase the offered rate until the system violates a predeclared latency criterion or accumulates an unbounded backlog. Keep unsuccessful requests in the denominator. If a client concurrency cap throttles arrivals, report the realized rate as well as the intended one.

### 22.2 From component speedup to wall time

Suppose a disjoint fraction $f$ of baseline time belongs to operations sped up by $s$. The rest is unchanged and the new method adds overhead equal to fraction $h$ of baseline time. Then

$$
S=\frac{1}{(1-f)+f/s+h}.
$$

For $f=0.8$, $s=4$ and $h=0.05$, the overall speedup is $1/0.45=2.22$. This accounting assumes non-overlapping components, or components measured on the critical path. Adding every kernel duration in a concurrent trace can double-count time. Fusion may change costs outside the component being accelerated. Recompute the residual from the trace when that happens.

[DualQuant v1, Appendix I, Tables 11–12](https://arxiv.org/html/2610.13767v1) gives a useful example for Llama-3.1-8B on one RTX 4090. The packed W4A4 path uses INT4 with groups of 64. Its WikiText-2 perplexity is 6.74, close to the simulated 6.73 and above the same-harness BF16 value of 5.61. Packing fidelity and preservation of the baseline quality are two different checks.

| GPU time at batch 16, ms | BF16 prefill | W4A4 prefill | BF16 decode | W4A4 decode |
|---|---:|---:|---:|---:|
| 224 linear layers | 121.49 | 32.98 | 16.32 | 9.18 |
| Activation quantization | 0 | 3.09 | 0 | 0.72 |
| BF16 output head | 9.26 | 9.26 | 1.10 | 1.10 |
| Attention | 0.93 | 0.94 | 1.73 | 1.74 |
| Remaining components | 14.03 | 13.37 | 4.18 | 4.14 |
| Total | 145.71 | 59.64 | 23.33 | 16.88 |

The prefill linear layers improve by about $121.49/32.98=3.68\times$. Total prefill GPU time improves by $145.71/59.64=2.44\times$. For decode the corresponding ratios are $1.78\times$ and $1.38\times$. A useful diagnostic is to add the missing work back in. For prefill, 32.98 ms of linear computation plus 3.09 ms of activation quantization still leaves 23.57 ms elsewhere. A new linear kernel with zero execution time could improve this particular 59.64 ms path by at most $59.64/(59.64-32.98)=2.24\times$ if all other costs stayed fixed.

There is an important protocol detail. Prefill uses an 82-token prompt **without a KV cache**. Decode generates 100 tokens with a final cache length of 182. This test is useful for diagnosing arithmetic and launch costs. It cannot settle the behavior of an 8K cached prompt. The same paper’s memory subtotal of 5.92 GB also illustrates why an itemized ledger matters. It includes 3.49 GB of packed linears, 0.22 GB of scales, 2.10 GB of embedding and output-head weights, and 0.11 GB of runtime or allocator overhead.

### 22.3 The cache can move the bottleneck

For a conventional decoder with $L$ layers, $H_{kv}$ stored key/value heads, head dimension $d$, and $C$ active sequences of lengths $T_i$, the number of cached scalars is

$$
E_{KV}=2L H_{kv}d\sum_{i=1}^{C}T_i.
$$

The factor of two counts both keys and values. Use the number of **stored KV heads** in grouped-query attention. More query heads can consume the same keys and values. A weight matrix shared by all requests need only be resident once, while independent histories grow with the sum of lengths. Shared prefix pages or eviction policies change that sum. For a paged implementation, use occupied physical pages including the unused part of each final page and account for the block table.

A simple decode traffic model reads the weights once per step and scans each sequence’s full past KV cache once. In full attention this gives a first estimate

$$
D_{\rm step}\approx D_{\rm weights}+D_{\rm KV\,read}+D_{\rm KV\,append}+D_{\rm other}.
$$

The full cache size and bytes actually transferred can differ. A sliding-window operator may read only a suffix. An unfused kernel might read packed codes, write a high-precision temporary and read it back. A well-tiled implementation can reuse values within a thread block. Verify actual transfers with profiling counters where available.

#### Worked case B. A 24 GiB capacity exercise

Use a synthetic dense decoder with $L=32$, $H_{kv}=8$, $d=128$ and context $T=8192$. Let its quantizable matrices contain exactly $8\times2^{30}$ scalar weights. This number is chosen for transparent arithmetic. It is not the parameter count of a named 8B checkpoint. Reserve 3 GiB of a 24 GiB budget for unrelated allocations, fixed scratch space and runtime overhead, leaving 21 GiB for the weights and caches in this exercise.

Each sequence contributes $2\times32\times8\times128=65{,}536$ stored scalars per token. Its FP16 cache takes exactly 1 GiB. Suppose a two-bit cache has one 16-bit scale and one 16-bit zero point per 32 scalars, so each compressed token costs **three bits per scalar**. Keep the most recent 128 tokens of both streams in FP16, replacing their compressed copies. Under this idealized policy the cache occupies

$$
\frac{65{,}536}{8}\big[(8192-128)\cdot3+128\cdot16\big]
=214{,}958{,}080\ \text{bytes}=205\ \text{MiB}.
$$

Four-bit weights with one FP16 scale per 128 weights take 4,224 MiB. Their baseline FP16 equivalents take 16,384 MiB. For equal-length sequences, the memory-only upper bound under these assumptions is

$$
C_{\max}=\left\lfloor\frac{21\cdot1024-D_{\rm weights,MiB}}{D_{\rm one\ cache,MiB}}\right\rfloor .
$$

| Weight layout | Cache layout | Weights, MiB | One cache, MiB | Ideal resident sequences |
|---|---|---:|---:|---:|
| FP16 | FP16 | 16,384 | 1,024 | 5 |
| W4 group 128 | FP16 | 4,224 | 1,024 | 16 |
| W4 group 128 | Two-bit payload plus metadata and window | 4,224 | 205 | 84 |

This is a capacity calculation. It assumes no additional per-sequence workspace, no page fragmentation and no growth past 8,192 tokens. A server admitting exactly 84 sequences could fail during the next generation interval. A practical reservation must include the prompt and allocated future generation, graph buffers, per-request workspace and reload peaks.

The same numbers give a **traffic crossover** under the one-read assumption. Five FP16 caches exceed the compressed weight size. With the smaller cache, it takes 21 sequences. At batch 32 the compressed-cache scan is already 6,560 MiB per step, greater than the 4,224 MiB of weights. Further shrinking the weights can still save capacity, yet moving another bit out of the cache can have greater effect on bandwidth.

#### What an actual residual window does

The fixed-window calculation corresponds to a clearly stated policy. In [KIVI pp. 5–6](https://arxiv.org/pdf/2402.02750v2#page=5), keys accumulate in a full-precision tail until enough are present to quantize a block. The key tail then resets. Values instead retain a recent queue and quantize old entries as the queue advances. The study specifies group size 32 and residual length 128. Charge key and value tails separately over time. Measure just before, during and just after a flush. The flush can briefly require both the original and compressed storage.

A second complication arises when influential tokens are protected independently of recency. For $a$ anchors, a window of $r$ positions and an intersection of $u$, there are $a+r-u$ distinct protected tokens. If the implementation retains a compressed copy too, the extra storage grows again. The [AnTKV storage scenarios](../research_opportunities/storage/README.md) combine a hypothetical 1 MiB of codebooks with 64 anchors and 32 recent tokens. At 8,192 positions the 16-token overlap case saves 61,440 bytes in the one-layer fixture. That difference comes entirely from the set intersection.

### 22.4 Capacity, throughput and quality can disagree

[COMET v1, Figs. 11–12](https://arxiv.org/html/2410.12168v1) evaluates maximum throughput under the memory limit of one A100 80 GB SXM4. For input/output lengths 1,024/512 and 128/128 the authors report average throughput gains of 2.02× and 1.63× over TensorRT-LLM W4A16. A separate equal-batch Llama-3-8B comparison at 1,024/512 reports 1.37× against the best TensorRT-LLM configurations. These tests change model scope as well as the allowed batch and baseline. Subtracting 1.37 from 2.02 would not isolate the cache contribution.

A stronger test uses the same model, baseline engine and prompts in three passes.

| Pass | Hold fixed | Vary | Decision supported |
|---|---|---|---|
| Kernel and shape | Decoded input values, dimensions, hardware, warmup | Layout and kernel | Does the implementation reduce time at this shape? |
| Equal service load | Arrival trace, generated lengths, batch cap, memory cap | Precision and required operators | Does the request finish sooner at comparable quality? |
| Equal resource budget | Hardware count, memory, quality floor, latency limits | Admissible batch and scheduler configuration | How many useful requests can this deployment sustain? |

Quality deserves the same care. In the [KV benchmark v2 Table 6](https://arxiv.org/html/2407.01527v2), Llama-3-8B-Instruct moves from 45.2 mean LongBench score to 44.3 with two-bit KIVI. Passage retrieval rises from 67.0 to 67.5, while the LCC code-completion score falls from 57.2 to 50.8. A code assistant deployed under a one-point aggregate tolerance could pass the broad benchmark and still fail the main workload. Set domain-specific quality floors before measuring capacity.

For an arrival trace over elapsed time $\Delta t$, one useful service metric counts successful requests satisfying two latency limits,

$$
G_{\rm req}=\frac{\sum_i \mathbf1[\text{success}_i]\,
\mathbf1[\mathrm{TTFT}_i\le t_f]\,
\mathbf1[\mathrm{TPOT}_i\le t_p]}{\Delta t}.
$$

Use a separate policy for single-token outputs. Also report the number offered, queued, completed, rejected or timed out. For a fixed answer key, an additional indicator for correctness gives correct requests per second. With free-form generation it may be more defensible to enforce a separately measured quality threshold and report throughput only for qualifying systems.

### 22.5 The GPU count, batch and model must travel with the result

[MARLIN v1, Table 2](https://arxiv.org/html/2408.11743v1) is a useful exercise in reading denominators. Its vLLM generation experiments deliberately use short sequences, 64 inputs and 64 generated tokens, to keep attention from dominating. All entries below are ratios against each configuration’s FP16 baseline.

| Model and hardware | Batch 1 | Batch 16 | Batch 64 | Batch 128 |
|---|---:|---:|---:|---:|
| Llama-2-7B, one A10 | 2.93× | 2.74× | 1.78× | 1.20× |
| Llama-2-7B, one RTX 3090 | 2.69× | 2.30× | 1.28× | 1.11× |
| Llama-2-70B, two A100s | 2.55× | 2.42× | 1.52× | 1.19× |
| Llama-2-70B, eight A100s | 1.38× | 1.44× | 1.04× | 1.07× |

The declining advantage with batch is qualitatively consistent with the projection model in §21.2. The real model has many shapes, attention and communication costs. Small reversals in the table also warn against assuming a strictly monotone relationship. A 2.55× improvement on two GPUs cannot by itself tell us whether that deployment is faster in seconds than the 1.38× improvement on eight. Absolute baseline time is missing from the ratio.

[XFP v1, Table 7](https://arxiv.org/html/2605.14844v1) supplies a particularly clear paired comparison. On Qwen3.5-122B-A10B using RTX PRO 6000 Blackwell at tensor parallelism one, XFP produces 110 tokens/s and Marlin INT4 produces 73.6. Their ratio is 1.495. The XFP figure of 138 uses two GPUs. Comparing 138 with 73.6 bundles a layout change with an additional device. For a dedicated single stream, the corresponding XFP rates per allocated GPU are 110 and 69 tokens/s/GPU. The second option can reduce single-request time while consuming more GPU-seconds per token. Throughput under multiple concurrent streams requires its own test.

Mixture-of-experts models add another denominator. Imagine $E$ equal experts and $M$ tokens independently routed to one uniformly chosen expert each. If $I_j$ indicates whether expert $j$ is touched, then

$$
\mathbb{E}\left[\sum_{j=1}^{E}I_j\right]
=E\left[1-\left(1-\frac1E\right)^M\right].
$$

With eight experts and eight tokens the expected count is about 5.25. With 32 tokens it is 7.89. A single token reads only a fraction of the expert weights, yet a modest batch can touch almost all of them. Two routing traces with the same active count can produce different grouped matrix shapes and different communication imbalance. Record the distribution of rows per expert, cross-device transfers and the busiest rank. For real top-$k$ policies or correlated routes, use the observed trace.

A full-precision comparison can itself be hypothetical. [QMoE v1, Fig. 5 and Tables 7–8](https://arxiv.org/html/2310.16795v1) reports a c2048 checkpoint of 158.6 GB from a 3,142 GB reference. The uncompressed latency experiment aliases expert weights to make the run possible. This changes the memory working set. Label the runtime estimate separately from the directly observed compressed execution and separately from checkpoint compression.

### 22.6 Energy, occupied devices and the cost of preparation

Power is energy per unit time. For samples $P_j$ over intervals $\Delta t_j$, estimate energy by $\sum_jP_j\Delta t_j$. If $n$ tokens are delivered during precisely that interval, then

$$
e_{\rm token}=\frac{\sum_j P_j\Delta t_j}{n}
=\frac{\overline P_{\rm time}}{n/\sum_j\Delta t_j}.
$$

The average power must cover the same clocks, devices and activity window as the throughput denominator. A processor package measurement and an entire server measurement answer different questions. If subtracting idle power, include the idle estimate and publish gross energy too. Use sufficiently long repetitions to avoid attributing an entire short kernel to a single power sample.

[T-MAC v2, Table 5](https://arxiv.org/html/2407.00088v2) compares two-bit Llama-2-7B on Jetson AGX Orin.

| Path | Tokens/s | Power, W | Reported J/token | Power divided by rate |
|---|---:|---:|---:|---:|
| llama.cpp CPU | 7.08 | 15.0 | 2.12 | 2.119 |
| llama.cpp GPU | 20.03 | 30.8 | 1.54 | 1.538 |
| T-MAC CPU | 15.62 | 10.4 | 0.66 | 0.666 |

The displayed power and throughput are rounded, so recomputation can differ at the last decimal. Under a requirement of 15 tokens/s, both the GPU and T-MAC meet the rate and the CPU lookup path consumes less reported energy per token. Raise the requirement to 18 tokens/s and only the GPU meets it. A deployment decision needs both a target and a cost metric.

Offline quantization can also matter. Let $C_A,C_B$ denote setup cost in consistent units, and $c_A,c_B$ recurring cost per generated token under the same workload. If $C_A>C_B$ but $c_A<c_B$, the break-even count is

$$
n_\star=\frac{C_A-C_B}{c_B-c_A}.
$$

[CVXQ v2, p. 9](https://arxiv.org/pdf/2409.02026v2#page=9) gives 47 minutes for 64 iterations versus 18 minutes for the OWQ/GPTQ comparator on a 7B model and A100, excluding validation. Use the 29-minute difference **only as an example of setup time**. Suppose two hypothetical workflows on one identical device then serve 100 and 80 tokens/s, respectively. The more expensive setup saves $1/80-1/100=0.0025$ device-seconds per token. It breaks even at 696,000 tokens. Neither serving rate is attributed to CVXQ. If no recurring saving exists, extra setup time cannot be recovered in this metric. If a checkpoint is refreshed weekly, use the token volume before the next refresh.

### 22.7 A falsifiable serving study

Assume we want to know whether a lower-bit cache improves service for a code assistant that already uses W4A16. Keep the checkpoint, tokenizer, weight packing, model revision and accelerator fixed. The experiment should distinguish increased capacity from faster kernels.

1. **Declare the acceptance rule.** Choose prompt and completion distributions from a held-out trace. Set acceptable code-completion loss, p95 TTFT and p95 TPOT before testing. Include absolute rate and energy targets if the deployment uses them.
2. **Verify the representation.** On a small batch compare uncompressed outputs, fake-quantized outputs and the real packed path. Inspect the first mismatch in cache positions, dequantized vectors or logits. Check a short prompt, a page boundary, a residual flush and a long sequence. Preserve K and V layouts separately.
3. **Freeze the workload.** Replay identical prompt IDs, release times and generated lengths for the speed test. In a separate quality test allow natural stopping. For each configuration record prompt tokens, completed output tokens, failures and the actual scheduler batch at every step.
4. **Use paired interventions.** Start with FP16 cache, then quantize only keys, only values and both. Hold the window and number of stored positions fixed across compatible arms. Repeat with a memory-matched high-precision recent window or equivalent control. Record codebook and index bytes.
5. **Separate kernel and admission effects.** At fixed batch, test short and long contexts with identical output counts. Then allow each implementation to choose its sustainable batch under the same device budget and latency limits. Report both passes even if one shows a loss.
6. **Repeat independent runs.** Randomize configuration order across fresh server processes, warm each process, record thermal and power conditions, and pair comparisons on the same arrival trace. Report process-level uncertainty and per-request tails. Thousands of tokens from one request do not give thousands of independent replications.

A possible interpretation table follows.

| Observation | Explanation consistent with it | Discriminating measurement |
|---|---|---|
| Equal-batch speed flat, sustainable throughput up | More requests fit | Match the admission cap and inspect peak bytes |
| Faster short prompts, slower long prompts | Extra conversion or attention reads | Profile prefill, KV scans and temporary buffers by length |
| Better isolated kernel, unchanged request latency | Other operators or queueing dominate | Trace launch gaps and critical-path time |
| Lower power, higher joules per answer | The request runs longer | Integrate power over the same completed workload |
| Stable average quality, worse code completion | Task-specific harm | Compare per-example errors and calibration domains |

A positive result for capacity can justify deployment even when the kernel study finds no improvement. A negative result for quality can veto a favorable hardware comparison. Report the acceptance rule with the outcome so another reader can see which conclusion the evidence supports.

## Reproduce and extend

From the workspace root run

~~~powershell
python -B ptq/research_notes/check_serving_chapter.py
python -B -m unittest discover -s ptq/research_opportunities/storage
~~~

The [chapter checks](../research_notes/check_serving_chapter.py) use Python’s standard library and the [storage calculator](../research_opportunities/storage/README.md). They recalculate the projection table and validate selected arithmetic. They do not time a model, reproduce a paper’s reported measurements or certify a kernel.

**Exercises**

1. Change $K=N$ to 128 in §21.2. Explain why the denominator of $M_\star$ is negative at 200 operations per byte. What change to the activation or output format could move the ridge into reach?
2. Modify worked case B so that only keys retain 128 positions at FP16 and values retain 32. Compute the new memory limit. Which tests would identify transient memory during a flush?
3. For the RTX PRO 6000 result, derive the single-stream GPU-seconds required for 1,500 generated tokens at each degree of tensor parallelism. State one condition under which that metric ceases to describe a shared server.
4. Design a study that separates the energy cost of prefill from decode when a scheduler mixes both phases. Explain how you will avoid allocating the same power sample to both phases.

### Answers to the numerical exercises

**1.** As $M$ grows, the limiting intensity becomes $2KN/(Ks_X+Ns_Y)$. With $K=N=128$ and both operands at two bytes, it approaches 64 operations per byte. Even reducing both to one byte gives only 128. In this simplified model, using half a byte each raises the limit to 256. A real test must add scales, conversions and any change in arithmetic peak.

**2.** The key cache remains 102.5 MiB. For the value cache, replacing 96 protected positions with compressed values saves $96\cdot32\cdot8\cdot128\cdot(16-3)/8$ bytes, or 4.875 MiB. The pair uses 200.125 MiB. The residual budget of 17,280 MiB admits 86 such pairs. To assess peaks, measure after appending the last token of a group, during conversion, then after the old representation is released.

**3.** With the XFP rates in Table 7, one GPU needs $1500/110=13.64$ GPU-seconds. Two GPUs need only $1500/138=10.87$ seconds of elapsed time but occupy $21.74$ GPU-seconds. If another request can use the same devices concurrently, charging the entire allocation to each individual request would double-count. Instead divide total reserved device-seconds during a common observation window by the work completed in that window.

For the energy study, retain mixed execution as a separate category if phases overlap in the trace. Paired isolated runs can estimate the cost of each phase, but any gap between their sum and actual mixed execution should remain visible.

For the next step, [Chapter 24](ch24-evaluation.md) treats benchmark reliability and [the systems ledger](../research_notes/fast_systems/reading_ledger.csv) links the versioned readings behind the comparisons.
