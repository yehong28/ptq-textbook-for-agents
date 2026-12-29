# OmniQuant's training loop, checkpoint and inference paths

[Implementation guide](../README.md) · [Paper](https://arxiv.org/abs/2308.13137v3) · [Five reviews and their replies](sources/8Wuvhh0LYW.md) · OpenGVLab/OmniQuant at `feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14`

The Llama-2 W4A4 script starts with frozen floating-point weights, text windows and two activation statistics files. It fits a small set of parameters per block and saves them in `omni_parameters.pth`. The model used for perplexity still executes floating-point operations with simulated rounding. Real packing follows a separate weight-only branch. This trace uses local source, selected paper passages and the archived discussion. No training or model evaluation was run.

## Reconstruct the actual experiment

[The shipped 7B script](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/scripts/Llama-2/Llama-2-7b/w4a4.sh#L1-L5) invokes

```sh
CUDA_VISIBLE_DEVICES=0 python main.py --model /PATH/TO/LLaMa/Llama-2-7b --eval_ppl --epochs 20 --output_dir ./log/Llama-2-7b-w4a4 --wbits 4 --abits 4 --lwc --let --let_lr 1e-3 --alpha 0.75
```

Read [the paper's training paragraph](https://arxiv.org/pdf/2308.13137v3#page=7), [main.py L198–244](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/main.py#L198-L244) and the script together. LWC means learnable weight clipping. LET means learnable equivalent transformation.

| Setting | Paper description | Parser defaults | Script after parsing |
|---|---:|---:|---:|
| LWC learning rate | 0.005 | 0.01 | 0.01 |
| LET learning rate | 0.01 | 0.005 | 0.001 |
| Epochs for this precision | 20 | 10 | 20 |
| LWC and LET | Both | Neither | Both |

Positive epochs require at least one method. The [optimizer assignment](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L243-L249) confirms these rates actually reach their named groups. The script also chooses α = 0.75 instead of the parser's 0.5. Keep all these settings in a reproduction log.

[models/LMClass.py L18–31](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/models/LMClass.py#L18-L31) loads the model in FP16 on CPU. [main.py L260–309](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/main.py#L260-L309) sets a 2,048-token window and freezes every original parameter. [datautils.py L35–54](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/datautils.py#L35-L54) draws windows from tokenized WikiText-2 training text. Defaults are seed 2 and 128 samples. [The cache key](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/main.py#L316-L352) contains family, corpus and sample count, omitting seed, tokenizer revision and model size. Changing the seed on a cache hit can repeat the exact windows.

The [statistics generator](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/generate_act_scale_shift.py#L25-L94) takes per-input-channel maxima of absolute values and a separate running midpoint of the extrema. Midpoints update with weights 0.99 old and 0.01 new. Both files are loaded with LET, even though the Llama branch disables shift updates. The [README](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/README.md#L81-L92) describes obtaining them externally or generating them. Neither statistics directory was present in the inspected checkout.

## Two input streams determine what gets corrected

[quantize/omniquant.py L102–181](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L102-L181) replaces block zero temporarily. The replacement captures inputs, mask and position IDs and raises `ValueError` to stop the forward. Check the number captured, since other value errors are swallowed too. The initial token states occupy one `[128,2048,4096]` buffer for a width-4096 model. At two bytes per entry that is 2 GiB. The quantized stream aliases this allocation. A separate teacher copy brings the total to 4 GiB. The optional extra target adds another 2 GiB, before weights, gradients and temporaries.

The clearest lines are [the two calls to the same block](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L207-L218) and [the loss](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L251-L270). Let B be the current unquantized block, X the teacher prefix output and Z the already compressed prefix output.

- Turn off both quantizers. Overwrite the teacher buffer with `a=B(X)`. With `--aug_loss`, also store `b=B(Z)`. Neither target receives gradients.
- Enable activation rounding. Build temporary transformed and rounded weights, then evaluate `y=B_quant(Z)`. Minimize mean squared error to a. The optional term adds mean squared error to b. This script uses only a.
- **Worked example.** If a scalar teacher gives 10 and the same block on the perturbed prefix gives 6, matching the teacher alone favors 10. The augmented sum is `(y−10)²+(y−6)²=2(y−8)²+8`. It favors 8. A larger reported training loss can therefore reflect the irreducible disagreement of two targets. Comparing absolute loss between these runs would mislead.

## Which tensors learn?

[The paper](https://arxiv.org/pdf/2308.13137v3#page=5) credits SmoothQuant for scaling and Outlier Suppression+ for shifting. OmniQuant fits transformation parameters jointly with clipping strengths measured relative to each transformed weight range. [quantize/int_linear.py L23–65](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/int_linear.py#L23-L65) registers original weights as buffers and selects temporary weights in the training forward. Ordinary weight quantization can remain disabled because [the temporary builder](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/utils.py#L62-L101) invokes it explicitly.

**LET.** [quantize/omniquant.py L217–240](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L217-L240) initializes scales from activation maxima raised to α and weight column maxima raised to 1−α, taking their ratio. Q, output and up projections supply statistics for the three named groups. Q/K scaling starts at ones. Llama creates zero shifts and sets `use_shift=False`. [The selector](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/utils.py#L8-L29) then places only names containing `smooth_scale` into the LET optimizer group. Shifts can still appear in saved state or be loaded from a prior run.

[The transformations](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/models/transformation.py#L24-L69) divide normalized inputs by s after subtracting δ, multiply downstream weight columns by s and add `Wδ` to the bias. V rows and output columns receive reciprocal scales. Q rows divide by a separate vector and K rows multiply by it.

**LWC.** [quantize/quantizer.py L65–80](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/quantizer.py#L65-L80) creates two logits initialized to 4 per output row, or per row and group. Their sigmoids start near 0.982. [Each forward](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/quantizer.py#L118-L159) recomputes lower and upper extrema along the last dimension, multiplies each by its own learned fraction, and for asymmetric W4 divides the resulting range by 15. It clamps the step to `[10⁻⁵,10⁴]` and rounds the zero point. [Rounding](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/quantizer.py#L15-L19) passes gradients through via a straight-through estimator. [Fake quantization](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/quantizer.py#L94-L115) clamps codes to 0–15 and decodes into floating values.

[models/int_llama_layer.py L117–163](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/models/int_llama_layer.py#L117-L163) applies rotary position embeddings before Q/K activation rounding. On `[batch,heads,tokens,head_dim]`, the final-axis reduction gives one range per token **per head**. Values are rounded before PV. Softmax probabilities pass the 16-bit bypass despite the `fix0to1` setting. Cached K/V, when requested, are captured before these matmul quantizers. W4A4 here does not establish a packed four-bit cache.

At batch one, 20 epochs over 128 windows yield 2,560 attempted AdamW updates per block. The loop uses floor division, dropping a remainder at larger batch sizes. [AMP scaling](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/utils.py#L27-L45) can skip updates. Block parameters are converted to float for training, then half before [folding and replay](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L275-L293). Replay now updates Z for the next block.

## What the saved file can reproduce

- [The checkpoint filter](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/utils.py#L31-L42) collects parameter names containing `smooth` or `bound_factor`. The cumulative dictionary is overwritten after each trained block. It contains neither optimizer moments nor the complete base weights. [Zero epochs with resume](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/README.md#L120-L131) loads each block with `strict=False`, folds and quantizes it, then skips fitting and replay. A partially written dictionary can lack later block keys.
- [main.py L354–370](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/main.py#L354-L370) optionally removes selected parameters and calls `save_pretrained`. It deletes clipping factors unconditionally on remaining `QuantLinear` modules, a risk for LET-only runs. A directory alone does not prove a standard loader reinstates dynamic activation quantizers.
- [The W3A16g128 script](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/scripts/Llama-2/Llama-2-7b/w3a16g128.sh#L1-L4) enables LWC only. Adding `--real_quant` routes 3-bit weights to AutoGPTQ CUDA and 2/4-bit weights to Triton, passing CPU weights and reshaped scales and zeros to external `pack`. [The assertion](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py#L294-L310) excludes W4A4. Exact packing lives outside this tree.
- [Perplexity evaluation](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/main.py#L85-L143) moves the single-device Llama model onto the GPU. A positive `--limit` breaks after the indexed window but retains the full denominator. For two equal-loss windows scored out of ten, reported perplexity would be true perplexity to the power 0.2. Keep the default −1 or normalize by scored targets.

## Two checks before interpreting a gain

**From review.** [WDuc asked for LET alone](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=nw1QzsAplF). [The authors' LLaMA-1-7B ablation](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=HrjzzDJZoC) reports 48.30 average accuracy with learned scaling, 48.10 with predefined shifting added and 48.84 with learned shifting. This checkout's Llama optimizer excludes shifts. Compare the same model, windows, rates and clipping status while varying only shift initialization and optimizer membership. Record actual parameter deltas. The [review record](sources/8Wuvhh0LYW.md) explains the version uncertainty.

**Independent code check.** [Q/K folding](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/models/transformation.py#L108-L114) precedes rotary mixing. For one rotary pair let `q=(1,0)`, `k=(0,1)`, scale `(2,1)` and a relative quarter turn mapping k to `(−1,0)`. The raw dot product changes from −1 to −0.5 after reciprocal scaling. Tying both scales to 2 restores −1. Compare unrestricted and pair-tied scales with rounding disabled over different positions, then repeat with W4A4. If trained pairs are effectively tied and scores agree, the algebraic risk may have little practical cost.

## Compute evidence

[Table A12](https://arxiv.org/pdf/2308.13137v3#page=17) reports 1.1 hours weight-only and 1.6 hours weight-activation for LLaMA-7B on one A100 80 GB at 20 epochs. These are reference timings for the earlier family. A 7B checkpoint evaluation or reduced block test is plausible on one card. The [134.2 tokens/s result](https://arxiv.org/pdf/2308.13137v3#page=9) is W4A16g128 with MLC-LLM. It cannot establish this W4A4 script's throughput. The same table reports FP 65B out of memory. No complete campaign cost or local wall time was established.

[Compare implementations](../calibration.md) · [Check the arithmetic](../checks/calibration.py)
