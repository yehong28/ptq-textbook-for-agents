# RPTQ and the channel order at each contraction

**Can you change every channel's neighbors without changing attention?** Yes, provided both operands of each contraction see the same permutation along the contracted dimension and each residual addition sees the original channel order. The key implementation artifact is a permutation plus **variable cluster lengths**. A permutation alone preserves the dense map but cannot identify the quantization groups.

[Paper](https://arxiv.org/abs/2304.01089v4) · hahnyuan/RPTQ4LLM at `96190691f02be6b27ba24d5a73574dbf9a8336c6`. This analysis follows the source. The example below is a scalar check, without a downloaded model or GPU run.

## Follow the OPT example

[The released command](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/README.md#L18-L27) starts from a base OPT checkpoint.

```sh
python main.py opt-1.3b --wbits 4 --abits 4 --eval_ppl --tasks lambada_openai,piqa,arc_easy,arc_challenge,openbookqa,boolq
```

[main.py L153–214](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/main.py#L153-L214) defaults to seed 2, a mixed corpus, 128 samples, all five reorder operations, static activation quantizers and GPTQ with 1% damping. The cluster counts are 32, 4, 4, 32 and 32 in order. [The paper settings](https://arxiv.org/pdf/2304.01089v4#page=7) specify 256 samples and min-max calibration. Here the default activation metric is `ema_minmax`.

**Count real windows before trusting the fit.** On a fresh load, [datautils.py L119–134](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/datautils.py#L119-L134) concatenates `nsamples // 3` windows each from WikiText-2, PTB and C4 in that order. Requesting 128 gives 126. [quantize/opt_reorder_quantize.py L108–148](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/quantize/opt_reorder_quantize.py#L108-L148) preallocates 128 zero-filled rows, captures one first-block input per window, remembers only the last mask and catches any `ValueError`. [The replay](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/quantize/opt_reorder_quantize.py#L205-L211) iterates 128 times. Two synthetic zero rows therefore enter the first block if all 126 captures succeed. They can become nonzero after biases and subsequent blocks. Requesting 256 the same way would give 255.

Verify the actual count, whether every sample can reuse the last mask and the order of documents. [The cache filename](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/main.py#L250-L269) omits the seed and tokenizer revision. The [model wrapper](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/models/opt.py#L18-L31) takes dtype and maximum positions from the checkpoint. With 2,048 positions, width 2,048 and FP16, the two replay buffers alone occupy 2 GiB.

## Build the permutations before rounding

[quantize/reorder_utils.py L11–54](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/quantize/reorder_utils.py#L11-L54) tracks global per-feature maxima and minima across batches and tokens. [The clustering code](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/quantize/reorder_utils.py#L87-L121) feeds pairs of extrema to CPU K-means, using ten initializations and random state zero. For Q and K together the point has four coordinates. Sorting labels groups features contiguously, and `bincount` gives the missing length information. For R2 and R3 the solver runs independently inside each head and concatenates offset indices. Check that every index occurs once, counts sum to width and each head maps into itself.

Read [the hooks](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/quantize/opt_reorder_quantize.py#L164-L203) beside [the clustering calls](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/quantize/opt_reorder_quantize.py#L213-L283). Projection matrices use PyTorch's `[out,in]` convention.

| Edge | Observations | Matching change |
|---|---|---|
| [R1](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/quantize/opt_reorder_quantize.py#L22-L35) | Attention LayerNorm output | Gather the last dimension and apply the same index to **columns** of Q, K and V. |
| [R2](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/quantize/opt_reorder_quantize.py#L38-L47) | Joint Q and K projection outputs | Apply the same within-head index to Q and K **rows and biases**. The head dot product is preserved. |
| [R3](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/quantize/opt_reorder_quantize.py#L50-L58) | Input to the attention output projection | Reorder V rows and bias, then output projection columns. Probabilities mix tokens, so this feature permutation passes through PV. |
| [R4](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/quantize/opt_reorder_quantize.py#L61-L70) | Feed-forward LayerNorm output | Reorder its width and FC1 columns. The feed-forward tensor has already been flattened to two dimensions. |
| [R5](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/quantize/opt_reorder_quantize.py#L73-L80) | FC2 input after ReLU | Reorder FC1 rows and bias plus FC2 columns. Elementwise ReLU commutes with this permutation. |

[The actual residual additions](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/models/int_opt_layer.py#L300-L342) explain why neither output projection nor FC2 should independently permute its output rows. On an architecture with rotary embeddings, a Q/K permutation before rotation would additionally need to respect the rotation pairs or update the rotation itself. OPT's dot product check alone cannot certify such a port.

## Quantization makes the order matter

[The parameter builder](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/main.py#L273-L324) keeps LayerNorm outputs and probabilities at eight bits in W4A4. [Q/K/V linear inputs](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/models/int_opt_layer.py#L40-L67) avoid another quantizer because the preceding norm already handles them. With `--only_quant_kv`, Q, ordinary activations, norm outputs and probabilities bypass rounding at 16 bits. K and V still use `abits` and weights still use `wbits`.

[Static calibration](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/quantize/quantizer.py#L201-L233) combines observed extrema with weights 0.99 old and 0.01 new under the default metric. It broadcasts each cluster's extrema back across its members. Distinguish this order-sensitive step from the global-extrema pass used for clustering. For b bits it uses `s=(max−min)/2^b`, subject to clipping, and rounds `z=−(max+min)/(2s)`. [The signed grid](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/quantize/quantizer.py#L50-L57) ends at `2^(b−1)−1`.

**Worked example.** Consider four channels with symmetric calibration bounds ±1, ±8, ±1, ±8. Two contiguous pairs initially both need the wide range. At four bits the step is 1 and a value 0.375 rounds to zero. With order `[0,2,1,3]` the first pair has step 0.125 and represents 0.375 exactly. But +1 becomes 0.875 because code 8 saturates at 7. This gives a way to distinguish the released grid from one using 15 intervals. For a second check, Q = (1,2) and K = (3,5) give 13. Swapping both preserves 13. Swapping only K gives 11.

## What runs at inference?

[quantize/quant_transformer_layer.py L17–81](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/quantize/quant_transformer_layer.py#L17-L81) installs GPTQ hooks and calibrates activation ranges. [Ordinary static calibration returns x unchanged](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/quantize/quantizer.py#L117-L134), while the probability rule rounds immediately. GPTQ fits grids on reordered weights and [uses the current column's parameters](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/quantize/gptq.py#L83-L123). Compensation reaches later columns across cluster boundaries. [The final replay](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/quantize/quant_transformer_layer.py#L81-L116) uses reconstructed half weights and calibrated activations before the next block.

**Audit storage separately.** [LayerNorm](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/quantize/reorder_layer_norm.py#L6-L37) defaults to an explicit gather. [Self-attention](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/models/int_opt_layer.py#L112-L142) appends decoded floating K/V after simulated rounding. [The optional weight branch](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/quantize/quant_transformer_layer.py#L86-L100) passes a tensor as the buffer name, an apparent error, and [the linear wrapper](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/quantize/int_linear.py#L59-L81) would unpack before floating multiplication. Compare all five transforms with rounding disabled first, then freeze calibration samples and compare cluster assignment against random within-head permutations with identical group lengths. Inspect cache bytes and profile gathers independently. [The evaluation loop](https://github.com/hahnyuan/RPTQ4LLM/blob/96190691f02be6b27ba24d5a73574dbf9a8336c6/main.py#L106-L138) disables cache use during perplexity measurement. Its result cannot validate packed decoding, latency or hardware savings.

[Compare implementations](../calibration.md) · [Check the arithmetic](../checks/transforms.py)
