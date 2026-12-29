# Inference kernels and serving

A four-bit layer can call a floating-point matrix multiply, a fused matrix-vector kernel or an integer matrix multiply. The same checkpoint can take different paths within one request. Predict performance by following a tile from memory to the accumulator.

## Core

### Give the bytes a meaning

Write $W$ with shape $[m,d]$, and $X$ with shape $[d,n]$. Many libraries pass a contiguous $[n,d]$ activation array representing $X^\top$. Each row of that array is a token. The mathematical product $UX$ uses reconstructed weights $U$, even if the implementation never stores the full matrix $U$.

Take a simple row-major format. Each byte holds two unsigned codes, earlier input channel in the low nibble. Each group of $G$ input channels in one output row has a step $s$ and zero point $z$. With even $d$ and complete groups, decode one weight as follows.

```python
def weight(buf, steps, zeros, i, j, d, G):
    byte = buf[(i * d + j) // 2]
    c = (byte >> (4 * (j % 2))) & 15
    g = i * (d // G) + j // G
    return steps[g] * (c - zeros[g])
```

Byte `0xE3` with $s=0.25$ and $z=8$ yields $-1.25$ then $1.5$. Reversing nibbles preserves a histogram. It swaps the responses to two basis inputs.

Production packers often interleave rows and permute channels to feed a warp. Start with the physical offset map and decode a small tile independently. Probe channels on both sides of a group boundary, the last valid channel and a padded tile. Verify padding decodes to zero or is masked. With a nonzero zero point, clearing bytes can introduce real weights.

### Decide when to apply the scales

A W4A16 kernel may unpack weights into floating-point registers, multiply by floating activations and accumulate in higher precision. A W4A8 kernel can instead construct integer operands. To see what that requires, take one output row, one token and one group of length $G$. Write weight codes $c_j$, activation codes $a_j$ and respective zero points $z_w,z_x$. The centered integer dot product expands to

$$D=\sum_j c_ja_j-z_w\sum_j a_j-z_x\sum_j c_j+Gz_wz_x.$$

Its real contribution is $s_ws_xD$. The weight sum can be stored ahead of time. The activation sum depends on the current token. Centering one operand inside a kernel can remove a correction, provided the centered values fit the operand type.

A single scale can follow the entire reduction when the product $s_ws_x$ is constant along that reduction. With group products $0.5$ and $2$, integer partial sums $10$ and $-10$ contribute $-15$. Adding the integers first destroys this information. Either rescale group partials or convert them to shared units before accumulation.

Check the accumulator separately. Two signed INT8 operands can contribute $(-128)^2=16{,}384$ per term. At $d=4{,}096$, the absolute sum is bounded by $67{,}108{,}864$, safe in INT32. That bound already exceeds the range where FP32 represents every integer exactly. Record the intermediate types and where each rounding occurs. An unfused floating reference is useful for measuring error. An exact integer reference is useful for finding code and offset bugs.

### Put a price on reading the weights

Count a multiply-add as two operations. Model one projection with $n$ tokens, $b$ stored bits per weight including metadata and two bytes per input and output. Assume a cold, single read of each tensor and one output write.

$$F=2mdn,\qquad D=md\,b/8+2n(d+m).$$

At bandwidth $B$ bytes per second and arithmetic ceiling $P$ operations per second, the ideal time in this model is

$$t_{\mathrm{ideal}}=\max(D/B,F/P).$$

Take $m=1{,}024$, $d=4{,}096$, $B=10^{12}$ and $P=2\times10^{14}$. Give both paths the same arithmetic ceiling. A W4A16 format with two 16-bit fields per 128 weights costs $4.25$ bits per weight. Its weight traffic is 2,228,224 bytes against 8,388,608 for FP16.

| Tokens in call | FP16, µs | W4A16, µs |
| --- | --- | --- |
| 1 | 8.40 | 2.24 |
| 64 | 9.04 | 2.88 |
| 128 | 9.70 | 5.37 |
| 512 | 21.47 | 21.47 |

These are modeled times. The two terms cross near 265 tokens for FP16 and 70 for W4A16. During decode a short batch may spend most of its time reading weights. Prompt prefill can amortize that read across hundreds of tokens. At high reuse, unpack instructions, staging and arithmetic throughput matter more. Cache hits can reduce traffic below our cold-read assumption. Materializing $U$ adds a write and a subsequent read to the logical traffic.

## Methods

### QServe reconstructs an integer operand

To avoid floating-point rescaling inside the reduction, [QServe, equations 4–5](https://arxiv.org/pdf/2405.04532v3#page=5), introduces an intermediate signed INT8 weight. First choose a floating scale $s_i$ per output row and round weights into integer units. Then encode each group of those integers with four-bit codes $c$, integer step $r$ and zero point $z$.

$$u=r(c-z),\qquad U_{ij}=s_i u.$$

Once the kernel reconstructs $u$, it can multiply by signed INT8 activations, accumulate across groups and apply the row and token scales once. The critical constraint is that **every reconstructed integer must fit**.

The paper gives a group spanning $[-113,120]$. Rounding the range divided by 15 upward gives $r=16$ and rounding $113/16$ to nearest gives $z=7$. Rounding $120/16$ to 8 gives code 15, hence reconstructed integer 128. A signed byte holding that bit pattern reads as $-128$.

QServe restricts the first stage to $[-119,119]$. With the same ceiling rule the largest nonzero group step is $\lceil238/15\rceil=16$. Nearest rounding within the code range introduces at most half a step, so the outer reconstructed magnitude is at most 127. Include saturation and degenerate groups in the exporter tests. The smaller first-stage range spends precision to make the cheaper instruction sequence legal. Replacing this exporter with a generic INT4 packer can violate the kernel's range assumptions.

### Follow four byte lanes through the kernel

The hardware path stores a scaled offset. For $r=12$ and $z=7$, the additive term is $-84$, encoded as byte `0xAC`. Multiplying codes $(0,7,8,15)$ by 12 gives unsigned bytes $(0,84,96,180)$. Adding the offset separately in each byte, modulo 256, then interpreting the bytes as signed gives $(-84,0,12,96)$.

[DeepCompressor’s converter, lines 97–144](https://github.com/mit-han-lab/deepcompressor/blob/69f3473f5e1c1504bae35cc50c7858ef900a9b17/deepcompressor/backend/qserve/utils.py), checks the unsigned product and negates the offset before packing. The [OmniServe CUDA kernel, lines 278–326](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu), separates nibbles with bit masks. Multiplying a register of four spaced codes by one scalar works because each product fits a byte. A carry into the next lane would corrupt its neighbor. The subsequent `__vadd4` performs independent byte additions.

Trace the same file to the signed INT8 multiply with INT32 accumulation at line 139. Lines 622–627 convert partial sums to FP32, apply floating scales and store FP16. Line 657 fixes the group size at 128.

The logical four-bit zero point in equation 5 consequently occupies a byte in the [grouped module, lines 43–101](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/omniserve/modeling/layers/quantized_linear/w4a8_linear.py). With $d=4{,}096$, the registered weights and metadata cost

$$4+(8+8)/128+16/4096=4.12890625$$

bits per weight before bias and alignment. Count these buffers when estimating capacity. Use the logical equation when designing a scalar reference, including the exporter's conversion to the additive offset.

### Look for a dispatch boundary

[VPTQ, Appendix D.2](https://arxiv.org/pdf/2409.17066v2#page=16), describes reconstructing FP16 weights for long prompts and fusing codebook lookup with matrix-vector multiplication during decoding. The release makes a precise decision in [quant_gemm.py, lines 213–274](https://github.com/microsoft/VPTQ/blob/942c3151026c26a5fae62807c65c630ff19e3893/vptq/ops/quant_gemm.py). In simplified Python the predicate is

```python
def use_fused(x, cuda_ops_installed):
    rows = x.numel() // x.shape[-1]
    return rows < 3 and cuda_ops_installed
```

With the extension installed, a single sequence decoding one token uses the fused path. Two active sequences can still use it. Three sequences decoding one token each reach dequantization followed by `F.linear`. One sequence verifying three speculative tokens can also cross this boundary. Without the extension, even one token reaches a fallback.

Design a sweep at one, two, three, four and eight rows. Keep the checkpoint, device, dtype and projection fixed. Check numerical agreement with the same decoded matrix. Record the selected kernel, temporary allocation size and elapsed time per call and per token. Inspect a timeline for the first materialized weight tensor at three rows. A larger allocation can coexist with lower time per token if the matrix multiply uses the hardware better.

Repeat with the scheduler enabled. Continuous batching changes the flattened row count at each step. A latency distribution may mix kernel families even with a single generation setting. Preserve the shape histogram in the benchmark record so another engineer can reproduce that mixture.

### Measure a call before timing a service

For a single CUDA stream, event timing can isolate a sequence of device operations. Supply an inference callable using preloaded tensors, with compilation and initialization already complete. This PyTorch example returns mean milliseconds per call.

```python
import torch

@torch.inference_mode()
def time_calls(call, repeats=100):
    for _ in range(10):
        call()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(repeats):
        call()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / repeats
```

Use the current device and stream throughout. Join any other streams before the stop event. Repeated calls may see warm weights in cache. Test a cold or larger working set separately, and report both conditions. For decode, restore an equivalent cache length before each trial or specify the exact sequence of lengths traversed.

Collect independent timing batches, then profile a representative subset separately. Compare memory traffic, integer and floating instructions, occupancy and launch gaps. Look for a temporary matrix, type conversions and synchronization between kernels. If traffic falls yet time grows, inspect the instruction mix and available parallelism before blaming the quantizer.

Averaging over 100 calls smooths timer noise. It also suppresses tail behavior. Keep individual request timestamps for service percentiles. Device events omit queueing before the first recorded event and host postprocessing after the last. They answer a narrower question than the one a client asks.

### Hold the workload still

Start with fixed prompt and output lengths to compare execution. Prefill processes a prompt and supplies logits for the first generated token. With ordinary cached generation, producing $N$ tokens then takes $N-1$ additional forward steps. Include the sampling work and state which step produced the first reported token.

[OmniServe’s benchmark, lines 28–72 and 84–121](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/qserve_benchmark.py), queues a configured batch, synchronizes around an engine loop and counts the lengths of returned output lists. It sets 1,024 input tokens and 512 generated tokens, constructs an engine each round and prints throughput even for rounds labeled warmup. Verify the meaning of an output entry before reusing this counter in a streaming or speculative engine.

For a service test, replay the same arrivals, prompt lengths and generation limits. Record the following quantities together.

- **First-token latency.** Measure from client submission to first visible token, including queue time.

- **Inter-token latency.** Preserve token timestamps. Distinguish pooling every gap from averaging within requests before taking percentiles.

- **Throughput.** Divide delivered tokens by elapsed wall time over a declared interval. Track rejected and unfinished requests.

Sweep offered load until a latency target fails. Compare capacity under that target and compare latency at the same offered load. A larger cache budget can admit more requests even if isolated kernel time stays flat. Finally restore normal stopping and scoring. Extra generated tokens can consume the speedup observed at fixed length.

## Future work

### Where should fusion stop?

VPTQ's two-row cutoff makes a falsifiable prediction about one implementation. A portable decision rule would need to explain *why* the faster path changes. Fusing lookup avoids writing reconstructed weights. It can also increase register pressure and duplicate centroid reads across token tiles. Materialization pays a fixed cost, then hands a regular matrix to an optimized library.

Implement both routes for the same indices, codebooks, permutation and output type. Force each route at every tested shape, first checking errors against the same decoded reference. Include one intermediate design that decodes a tile into shared memory for reuse by several token rows. Sweep row count, codebook footprint, vector length and hidden width. Repeat with hot centroids and after a realistic sequence of unrelated layer calls.

If the crossover is dominated by the avoided write, it should track measured bytes saved divided by sustained bandwidth. If register pressure dominates, reducing the fused tile size may move the crossover even at equal external traffic. Inspect spills and active warps before interpreting that change. If centroid locality dominates, permuting table entries and remapping indices to preserve the reconstructed matrix can change timing while leaving arithmetic fixed.

Fit the decision rule on a subset of shapes and predict the rest on another device. Report the extra time over choosing the faster route separately for each shape, weighted by real call frequencies. Include dispatch overhead and graph capture constraints. A crossover that moves between devices argues against embedding a single row threshold in the checkpoint format.

### Can scheduling erase a kernel gain?

The QServe kernel changes tile geometry around 128 rows in [the launch code, lines 657–702](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu). A scheduler combining decode requests with prompt chunks can cross such a boundary repeatedly. A faster projection can also drain a queue sooner, reducing subsequent batch sizes and moving later calls into another regime. The shape distribution is partly an outcome of the optimization.

Record an arrival trace and each scheduled step's token count, context lengths and page occupancy. First replay the exact tensor shapes with both kernels offline. Then replay the original arrivals through each live engine with the same admission policy. Finally allow each engine a separately tuned prompt chunk size under a common tuning budget. Keep generation lengths fixed during this phase so changes in sample paths cannot create a throughput gap.

Test two predictions. If weight traffic dominates, the offline time savings should predict live gains at low load and short context. If cache bandwidth or admission dominates, the savings should shrink at long context or appear as fewer queueing delays only when additional pages become available. Repeat while reserving equal cache capacity on both systems to isolate that second effect.

Compare the largest offered load that meets a declared first-token and inter-token latency target. Resample whole arrival bursts to represent correlated congestion. A gain that vanishes after matching the page budget is evidence for a capacity advantage. A gain confined to an offline trace warrants a scheduler experiment before recommending deployment.
