# AWQ from a Llama search file to the INT4 kernel

[Implementation guide](../README.md) · [Paper](https://arxiv.org/abs/2306.00978v6) · mit-han-lab/llm-awq at `d6e797a42b9ef7778de8ee2352116e0f48a78d61`

A local floating checkpoint plus calibration text produces a small set of rescaling vectors and clipping bounds. Apply those to a fresh copy of the weights before choosing dense simulation or packed inference. The **search file**, **simulated model** and **packed state dictionary** are three different artifacts. This walkthrough traces source only. It includes no measured runtime, generation or numerical reproduction.

## The four commands depend on one another

Begin with [the Llama3-8B recipe](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/README.md#L186-L220).

```sh
python -m awq.entry --model_path /PATH/TO/LLAMA3/llama3-8b --w_bit 4 --q_group_size 128 --run_awq --dump_awq awq_cache/llama3-8b-w4-g128.pt
```

[awq/entry.py L112–152](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/entry.py#L112-L152) checks for a local model directory, disables the transformer cache and selects the tokenizer. The example overrides the defaults of unspecified bit width and group size −1. It keeps FP16 and affine zero points. The [search branch](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/entry.py#L189-L224) requires an output path, calls `run_awq`, saves its dictionary and **exits**. If that path already exists, [main exits before model construction](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/entry.py#L294-L297). No check compares data, weights or bit settings with the old file.

For the remaining commands retain the same model, width and group size.

| Goal | Additional arguments and observed control flow |
|---|---|
| Check simulated perplexity | `--load_awq SEARCH --q_backend fake --tasks wikitext` applies the saved transforms, rounds back to floats and runs dense layers. |
| Save packed parameters | `--load_awq SEARCH --q_backend real --dump_quant quant_cache/llama3-8b-w4-g128-awq.pt` writes the CPU state dictionary and exits. |
| Check packed perplexity | `--load_quant quant_cache/llama3-8b-w4-g128-awq-v2.pt --tasks wikitext` creates empty modules, installs matching packed shapes, loads and dispatches the state. |

`SEARCH` is the first command's output path. The [export branch](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/entry.py#L225-L246) inserts `-v2` before `.pt` in this example. The README's fourth command omits it. [Loading](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/entry.py#L153-L188) bypasses search and folding. Supplying only `--w_bit` with the base weights and neither search nor packed file gives ordinary weight quantization. Both evaluation commands use [complete 2,048-token windows](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/entry.py#L299-L327) of WikiText-2 test with shifted targets.

## What reaches the scale search?

[awq/utils/calib_data.py L5–32](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/utils/calib_data.py#L5-L32) shuffles Pile validation with seed 42, skips empty encodings and documents longer than 512 tokens, then concatenates up to 128 accepted encodings. For total length L, the model receives `floor(L/512)` complete blocks. The cutoff of 512 is hardcoded separately from block size. Thus 128 documents of 128 tokens each produce **32** windows, with document boundaries inside windows. Fewer than 512 tokens total gives an empty list at the next concatenation.

[awq/quantize/pre_quant.py L121–171](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/pre_quant.py#L121-L171) moves embeddings and block zero to CUDA, captures its hidden input and keyword arguments, and stops the forward by raising `ValueError`. Check capture succeeded because the handler also catches unrelated value errors. Then [the per-block loop](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/pre_quant.py#L173-L240) caches every linear's inputs on CPU. A single `[32,512,4096]` FP16 cache costs 128 MiB. Identical Q/K/V inputs are stored under separate names. The loop assigns the next block's input **before** this block's search, folding and clipping. Later blocks therefore see a floating prefix. No compressed-prefix replay corrects accumulated errors.

[Equation 5 and its preceding paragraph](https://arxiv.org/pdf/2306.00978v6#page=5) credit prior work with folding inverse scales. AWQ uses mean absolute activation to choose which columns deserve more resolution in a shared low-bit weight group. The clearest evidence is [the candidate loop](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_scale.py#L109-L156).

1. `get_act_scale` takes the mean of absolute values over tokens for each input channel, despite the variable name `x_max`. See [awq/quantize/auto_scale.py L28–45](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_scale.py#L28-L45).
2. For each α in 0, 0.05, …, 0.95, compute `u=max(a^α,10⁻⁴)`, then `s=u/√(max(u)min(u))`. The stated endpoint 1 is absent. Temporarily replace selected columns by `Q(W diag(s)) diag(1/s)`, so the same cached input works for every candidate. Score output MSE after casting the difference to FP32. Restore the CPU snapshot after each trial. Strict improvement keeps the first minimizer. No gradient step is involved.
3. [The Llama branch](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_scale.py#L215-L256) scores Q/K/V changes at the attention output and gate/up at the MLP output. Up-to-down is scored at the down projection. V-to-output scaling requires matching matrix shapes, so grouped-query attention with a narrower V skips this pair. The up branch multiplies the nonlinear gate elementwise. Dividing up rows and multiplying down columns cancels without pushing a divisor through the gate nonlinearity.
4. [awq/quantize/auto_scale.py L449–480](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_scale.py#L449-L480) folds the winning factors into the preceding module and downstream weights. It also divides cached features for clipping. [The saved tuples](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_scale.py#L158-L171) identify the preceding module, consumers and selected vector.

**Hand calculation.** For channel means `[1,16]` and α = 0.5, the normalized vector is `[0.5,2]`. A row `[4,1]` becomes `[2,2]` and input `[2,3]` becomes `[4,1.5]`. Both dot products are 11. If scaling doubles the largest weight controlling a group's step, a factor of two on a salient channel can lose its expected resolution benefit. Scoring the actual rounded output detects this risk.

## Clipping selects one bound per output row and input group

[awq/quantize/auto_clip.py L11–63](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_clip.py#L11-L63) reshapes weights into `[out,1,groups,128]` and features into `[1,tokens,groups,128]`. It subsamples tokens by stride `floor(tokens/512)`, processes output rows in batches of 256 or 64, and tests symmetric bounds from 100% to 55% of each absolute maximum in five-point decrements. Each trial computes quantized group dot products and minimizes squared error over tokens **before summing groups**. Two equal and opposite group errors would cancel in the final linear output yet contribute twice here. Output widths incompatible with 64 trigger an assertion. A direct call with fewer than 512 tokens gives a zero stride.

[awq/quantize/auto_clip.py L67–98](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_clip.py#L67-L98) skips names containing `q_`, `k_`, `query`, `key` or `Wqkv`. This is a name filter. Skipped projections are still rounded later. Bounds have shape `[out,groups,1]`, so describing every clipping threshold as per-row loses an axis.

## How the kernel reads the result

[awq/quantize/quantizer.py L60–103](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/quantizer.py#L60-L103) uses `Δ=max(max−min,10⁻⁵)/15` and `z=clamp(−round(min/Δ),0,15)`. The fake weight is `Δ(clamp(round(w/Δ)+z,0,15)−z)`. This affine grid differs from the [paper's illustrative symmetric derivation](https://arxiv.org/abs/2306.00978v6). For an all-positive group spanning 2 to 3, the scale is 1/15 and z clips to zero, so the largest representable weight is only 1. The zero-point-free branch references `min_val` before assigning it, and [real conversion](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/quantizer.py#L125-L163) expressly requires zero points.

[awq/quantize/qmodule.py L139–199](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/qmodule.py#L139-L199) rebuilds integer codes from the rounded floats. [Packing](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/qmodule.py#L26-L65) permutes groups of 32, reorders eight lanes, interleaves four rows in 64-column tiles and stores four nibbles per signed int16. A 4,096-square matrix becomes `[1024,4096]`, or 8 MiB. Two transposed FP16 arrays, Δ and **−zΔ**, each have shape `[32,4096]` here, adding 0.5 MiB combined. This yields 4.25 bits per weight before bias. Other widths can incur [metadata padding](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/qmodule.py#L7-L23).

[awq/quantize/qmodule.py L201–224](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/qmodule.py#L201-L224) dispatches fewer than eight flattened token rows to GEMV and eight or more to GEMM. [GEMV](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/kernels/csrc/quantization_new/gemv/gemv_cuda.cu#L280-L335) rejects group sizes other than 128. [GEMM](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/kernels/csrc/quantization_new/gemm/gemm_cuda.cu#L1155-L1216) hardcodes 128. A successful G64 simulation cannot certify either route. Test the same row repeated seven and eight times against the decoded dense layer and inspect per-channel discrepancies before interpreting a perplexity change.

## Separating the algorithm from the speed claim

**Proposed comparison.** On one 80 GB GPU, a reduced 8B study could use identical tokens and group grids for nearest rounding, clipping alone, scaling alone and both, with matched grouped GPTQ as another baseline. Evaluate held-out text and a shifted corpus. If clipping alone matches both, attributing that gain to activation scaling needs new evidence. A prepared W4 checkpoint can test inference directly, skipping the search. Neither search time nor total campaign cost was measured here.

[The reported RTX 4090 comparison](https://arxiv.org/pdf/2306.00978v6#page=11) uses batch one, four prompt tokens, 200 generated tokens and median latency. FP16 fusion alone raises Llama-2-7B from 52 to 62 tokens/s. [TinyChat's ordinary benchmark](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/tinychat/benchmark.py#L247-L324) builds from config with `init_only=True` and times [256 decode steps](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/tinychat/benchmark.py#L81-L82). Its checkpoint message does not establish trained weights were loaded there. A timing run on an 80 GB card cannot reproduce the desktop and mobile campaign or verify the reported task quality.

[Compare implementations](../rounding.md) · [Check the arithmetic](../checks/calibration.py)
