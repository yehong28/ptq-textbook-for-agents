# GPTQ from calibration to one decoded token

[Implementation guide](../README.md) · [Paper](https://arxiv.org/abs/2210.17323v2) · IST-DASLab/gptq at `2d65066eeb06a5c9ff5184d8cebdf33662c67faf`

**What does a good perplexity number validate?** In the LLaMA driver it measures ordinary dense layers holding rounded, reconstructed weights. Packing is a separate operation *after* evaluation. A valid grouped 3-bit result can therefore yield a broken checkpoint. This trace follows the local source. The numerical examples are hand calculations. No model, compiler or kernel was run.

## Which activations reach each layer?

The [README example](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/README.md#L34-L38) starts with a converted checkpoint and fits 4-bit weights without gradient updates.

```sh
python llama.py LLAMA_HF_FOLDER c4 --wbits 4 --true-sequential --act-order --new-eval
```

Here `--new-eval` changes PTB and C4 evaluation. The initial calibration still requests `c4`. The grouped and packing branches below require different flags.

[Algorithm 1 and the experimental setup, pp. 5–6](https://arxiv.org/pdf/2210.17323v2#page=5) describe OPT and BLOOM, 128 C4 segments of 2,048 tokens, asymmetric row grids and a replay after each transformer block. The [repository update](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/README.md#L13-L23) adds LLaMA, activation ordering, finer replay and static groups. Those switches change the experiment.

1. [llama.py L246–325](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/llama.py#L246-L325) requires a corpus name. Defaults include seed 0, 128 samples, 1% damping, full rows (`groupsize=-1`) and **16 bits**, which skips GPTQ. Select a lower bit width without `--nearest` to enter the solver. The original C4 loader samples one training shard. Its length test admits exactly 2,048 tokens but the next draw then asks for a start in `[0,-1]`. It also omits the last valid start for longer documents. The same boundary appears during validation. See [datautils.py L54–100](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/datautils.py#L54-L100).
2. [llama.py L11–66](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/llama.py#L11-L66) disables caching and temporarily replaces the first block. The replacement stores its input, remembers the most recent mask and position IDs, then throws `ValueError` to avoid executing the rest. This handler also swallows genuine value errors. Verify the capture count and that masks and positions are interchangeable before using variable-length or padded samples. Two buffers shaped `[128,2048,4096]` in FP16 alone take 4 GiB combined. The driver takes the checkpoint dtype automatically.
3. [llama.py L70–129](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/llama.py#L70-L129) installs forward hooks on a subset of projections, replays every sample, removes the hooks and overwrites that subset's weights. By default all projections observe the same pre-update block. With `--true-sequential` the four subsets are K/V/Q, output, up/gate and down. The output projection then observes attention produced with rounded K/V/Q. Either way a final replay feeds the next block by swapping the two buffers. That costs two versus five block passes per sample. No separate full-precision teacher path is maintained.

## What the matrix actually records

For a linear map with weights `W[m,d]`, [gptq.py L17–58](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py#L17-L58) flattens inputs `[B,T,d]` into columns `X[d,BT]`. The counter increments by **B**. If it held N before this call, the recurrence is

```text
H_new = (N H_old + 2 X Xᵀ) / (N+B)
```

At equal length T this is 2T times the token-averaged second moment. Scaling all of H by one positive constant leaves the compensation ratios unchanged when damping scales with it and dead columns are absent. It changes the printed error scale. A rank-two input is treated as one sample. The output argument is used only in debug mode. The Gram product uses float32 inputs with TF32 disabled in [gptq.py L11–14](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py#L11-L14). One default FP32 `4096 × 4096` H takes 64 MiB. Q, K and V have separate accumulators even when their inputs coincide.

The driver requests per-output-row parameters and disables the MSE grid search. [quant.py L39–77](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/quant.py#L39-L77) extends each row's range to include zero and substitutes `[-1,1]` for an all-zero row. For the default asymmetric grid, with `M=2^bits−1`, it computes `s=(max−min)/M` and `z=round(−min/s)`. The column operation broadcasts `[m,1]` parameters and returns `s(clamp(round(w/s)+z,0,M)−z)` in floating point. See [quant.py L6–10](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/quant.py#L6-L10) and [quant.py L104–108](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/quant.py#L104-L108).

## Where the rounding error goes

[gptq.py L60–104](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py#L60-L104) clones W into FP32 and fits the initial grid **before** setting each zero-diagonal channel's weight to zero and H diagonal to one. Such a weight can still influence a full-row range. Static group fitting happens after this repair. Optional activation ordering sorts by descending repaired diagonal. After adding `λ=percdamp × mean(diag H)`, the code factors H, inverts it using the factor and takes another Cholesky factor. Despite its name, `Hinv` now holds an upper triangular U satisfying `UᵀU=(H+λI)⁻¹` for the repaired, ordered H. No retry handles a failed factorization.

Within each 128-column tile, [gptq.py L106–160](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py#L106-L160) rounds the current column w, saves `e=(w−q)/U[j,j]` and subtracts `e U[j,j:]` across the rest of the tile, including j. Thus the current column becomes q exactly in real arithmetic. One matrix multiplication applies all saved errors to later tiles. The printed loss sums `e²/2` before casting Q back to the original dtype. It is a local damped objective. It cannot measure the next block's inherited drift.

**Worked trace.** Take a fixed unit grid, one row `[0.4,0.4]` and `U=[[1,−0.5],[0,1]]`. The first code is 0. Subtracting `0.4 × (−0.5)` raises the second weight to 0.6, which rounds to 1. The two normalized errors are 0.4 and −0.4, giving printed loss 0.16. Independent rounding gives `[0,0]`. Using `(UᵀU)⁻¹=[[1.25,0.5],[0.5,1]]`, its half-quadratic loss is 0.26. With a fixed grid, splitting the tile after column one gives the same update.

**Changing the grid can break that equivalence.** A dynamic group refits from outer `W` at the group boundary while earlier within-tile corrections live only in `W1`. At group size 64 and tile size 128, the grid starting at column 64 misses the first 64 corrections although the weights rounded there include them. Static groups precompute grids in original order and use `perm[j] // groupsize` when reordered. Dynamic groups follow sorted order. Undoing the column permutation restores positions, without restoring a contiguous dynamic grid assignment.

## Test the saved representation separately

[llama.py L182–224](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/llama.py#L182-L224) evaluates dense weights over complete windows with shifted labels. Its nearest baseline always uses asymmetric full rows and refits in place for each corpus. Comparing it to symmetric grouped GPTQ changes several factors at once. [llama.py L226–237](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/llama.py#L226-L237) and [llama.py L312–329](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/llama.py#L312-L329) show two export hazards.

- `--save` calls the 3-bit packer regardless of bit width. Baseline and 16-bit paths never assign `quantizers`. For grouped GPTQ only the last active quantizer per layer is retained. No table holds all group grids.
- [quant.py L136–200](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/quant.py#L136-L200) stores one scale and one **scaled** zero per output. It re-encodes by rounding `(W+sz)/s` without range checks. Each 32 inputs become three int32 words, shape `[3 floor(d/32),m]`. Codes 10 and 21 straddle word boundaries, counting from zero. Out-of-range codes can spill into adjacent fields.

**Falsifiable diagnostic.** For full-row 3-bit export, first assert every reconstructed integer lies in 0–7. Unpack and compare every code, especially positions 10 and 21. Then feed basis vectors at those positions and compare each output minus bias to the decoded column. Repeat with two groups deliberately using different scales. A discrepancy before CUDA implicates metadata or packing. The ordinary kernel launches full 256-wide tiles, reads without tail checks and combines tile sums with atomic additions. Use aligned input and output widths and compare floating results with tolerance. The wrapper rejects more than one token. See [quant_cuda_kernel.cu L28–55](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/quant_cuda_kernel.cu#L28-L55) and [quant_cuda_kernel.cu L98–165](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/quant_cuda_kernel.cu#L98-L165).

## What one 80 GB GPU can establish

The [paper's comparison with OBQ](https://arxiv.org/pdf/2210.17323v2#page=3) explains the inherited quadratic correction. The clearest new implementation choice is [the tile update](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py#L130-L143). Sharing column order across rows lets one factor serve all rows and defers the expensive tail write. Row-specific greedy order would invalidate that shared update. A reduced OPT-125M test can compare compensation against matched asymmetric nearest rounding with the same grids, windows and starting weights. If the apparent grouped gain vanishes after matching grids, assigning it to compensation alone would be unjustified.

[Table 2](https://arxiv.org/pdf/2210.17323v2#page=6) reports 4.2 hours to quantize OPT-175B on one A100 80 GB. [Table 6](https://arxiv.org/pdf/2210.17323v2#page=8) measures something else, 71 ms/token with a packed checkpoint on one such card versus 230 ms/token in FP16 on five cards, batch one over 128 tokens. [The OPT benchmark instructions](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/README.md#L87-L105) save `opt175-3bit.pt` and load `opt175b-3bit.pt`. Use the same filename and record the [kernel switch](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/opt.py#L424-L425). [Loading](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/opt.py#L438-L463) exits after benchmarking. It skips the ordinary perplexity loop. One card can test the packed side given weights, tokenizer and compiled extension. It cannot reproduce that five-card baseline. Total campaign time and the cost of this LLaMA command remain unknown.

[Compare implementations](../rounding.md) · [Check the arithmetic](../checks/calibration.py)
