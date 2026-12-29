# BRECQ and the two inputs to a residual block

**What does the block learn to match?** For weight fitting, preserve the floating block's output on the original image path while feeding the candidate the compressed prefix's output. For activation fitting the released single-GPU driver instead captures both sides from the floating path. Keep three choices independent when porting the algorithm. Decide where the block ends, which prefix feeds each side and how to weight output errors.

[Paper](https://arxiv.org/abs/2102.05426v2) · yhhhli/BRECQ at `e455d62e93c70351961f8991c913b59435bd165f`. Source inspection only. The tiny calculations below require no model.

## Trace a ResNet-18 residual addition

The [README example](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/README.md#L47-L59) uses

```sh
python main_imagenet.py --data_path PATH/TO/DATA --arch resnet18 --n_bits_w 2 --channel_wise --n_bits_a 4 --act_quant --test_before_calibration
```

1. [data/imagenet.py L7–46](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/data/imagenet.py#L7-L46) uses ImageNet training images with random crops and horizontal flips, then normalizes each channel. Validation resizes and center crops. [main_imagenet.py L124–166](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/main_imagenet.py#L124-L166) collects 1,024 images by default without retaining the labels. The loader batch size is 64. Block fitting uses a separate default of 32. Save the realized crops when comparing training objectives.
2. [main_imagenet.py L171–202](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/main_imagenet.py#L171-L202) loads a pretrained network, sets evaluation mode and constructs `QuantModel`. [Its constructor](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/quant/quant_model.py#L7-L42) folds batch normalization and replaces recognized residual classes with specialized blocks. Other convolutions and linear layers become `QuantModule`. [Each wrapper](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/quant/quant_layer.py#L161-L210) retains a cloned floating reference and the live weights. Both paths use floating convolution or linear arithmetic.
3. [quant/quant_block.py L38–67](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/quant/quant_block.py#L38-L67) exposes the boundary. Conv1 includes the first ReLU and can round its output. Conv2 and a possible shortcut projection suppress their own activation rounding. The block adds the residual, applies ReLU, then optionally rounds that result. The teacher hook therefore observes the **post-add, post-ReLU** tensor. Matching just Conv2 would disregard changes arriving on the skip branch and would penalize differences that ReLU erases.
4. [The precision override](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/quant/quant_model.py#L52-L69) selects first and last wrapped weights for 8 bits. It changes activation quantizers on the first and penultimate wrapped modules and skips reconstruction of the first. This is traversal order. The penultimate wrapper can bypass its activation quantizer inside a block. Inspect the actual tensor entering the classifier before reporting it as 8-bit. Output quantization is later disabled on the last module.

## Cache the right pair

Follow [the capture hook](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/quant/data_utils.py#L112-L139). First turn quantization off, run to the selected module, save its input and output, then stop early. With `asym=True` run again with quantization enabled, replacing only the input. Calling the floating prefix X, the compressed prefix Z and the target block B, the resulting pair is `(Z,B(X))`. Disabling that second pass gives `(X,B(X))`. A third possible objective, `(Z,B(Z))`, would require an explicit fresh teacher evaluation.

**Worked example.** Suppose a scalar skip carries X = 3 in the teacher and Z = 2 in the compressed model. The teacher's residual branch contributes 1 on both inputs. Its target after ReLU is 4. A candidate constant branch of 1 perfectly imitates that branch, but outputs 3 and incurs block loss 1. Choosing 2 instead gives 4 and zero block loss. Feeding both sides X reverses the preference. This is an example of inherited error cancellation. It does not establish generalization beyond that paired sample.

[quant/data_utils.py L8–37](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/quant/data_utils.py#L8-L37) caches only complete batches. Requesting 1,023 images with batch 32 stores 992, and fewer than 32 leaves nothing to concatenate. The cache passes through CPU and returns to the GPU by default. A pair of FP32 tensors of shape `[1024,64,56,56]` occupies about 1.53 GiB, before temporary concatenations or gradients. Record actual counts and cache shape.

## Identify exactly what receives gradients

The first 64 images trigger lazy grid initialization. [quant/quant_layer.py L77–95](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/quant/quant_layer.py#L77-L95) fits each output channel separately under the recipe, giving convolution steps shaped `[out,1,1,1]`. [The range search](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/quant/quant_layer.py#L116-L143) tests 80 simultaneous endpoint shrinkages from 100% to 21%. The method string `mse` here evaluates the mean absolute error raised to **2.4**. A constant-valued channel gives zero trial ranges. Check for finite positive steps before fitting.

[The weight pass](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/quant/block_recon.py#L34-L56) replaces each wrapper's quantizer with AdaRound and optimizes the block's rounding logits together. For one weight w and fixed step Δ, the [relaxed code](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/quant/adaptive_rounding.py#L46-L69) is

```text
floor(w/Δ) + clamp(1.2 sigmoid(α) − 0.1, 0, 1)
```

Initialization recovers the fractional remainder before code clipping. The final hard decision adds one when α ≥ 0. [The loss](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/quant/block_recon.py#L147-L175) adds a 0.01-weighted sum pushing soft remainders toward endpoints after a 20% warmup. The exponent [falls linearly](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/quant/block_recon.py#L179-L196) from 20 to 2 despite the cosine wording in the docstring. Defaults give 20,000 steps per reconstruction unit.

[main_imagenet.py L200–244](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/main_imagenet.py#L200-L244) traverses whole blocks and handles standalone layers separately. Weight fitting hardcodes `asym=True` even though `--sym` is parsed. After weight-only validation the script initializes activation scales on 64 images. The second traversal omits `asym`, which [defaults to false](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/quant/block_recon.py#L10-L14). [Adam now optimizes initialized activation steps](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/quant/block_recon.py#L57-L81) with cosine learning-rate decay over 5,000 iterations. The driver supplies 0.0004 and p = 2.4. [Appendix B.4.4](https://arxiv.org/pdf/2102.05426v2#page=16) specifies 0.00004 for activation fitting.

## Does the example test Fisher weighting?

[Equation 10](https://arxiv.org/pdf/2102.05426v2#page=5) motivates squared-gradient weights. The driver chooses `opt_mode='mse'` in both passes. [The reduction](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/quant/quant_layer.py#L23-L30) sums over channels and averages over the remaining axes. No gradient cache is built in this mode. For residuals (1,0) versus (0,2), ordinary squared loss favors the first, 1 versus 4. Diagonal weights from derivatives (3,1) reverse that choice, 9 versus 4.

**Porting test.** Freeze the cached image pairs, grid initialization and training budget. Compare layer versus block boundaries and unweighted versus diagonal weighting separately. Inspect [the optional call](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/quant/block_recon.py#L76-L81) against [the helper signature](https://github.com/yhhhli/BRECQ/blob/e455d62e93c70351961f8991c913b59435bd165f/quant/data_utils.py#L40-L68). Positional `act_quant` binds to `damping`, leaving the activation flag false. The helper also adds one to absolute gradients. Verify those weights explicitly before attributing any gain to Eq. 10. Report hard-rounded held-out accuracy, including the mixed-precision exceptions. The README's 65.212% W2A4 result is author-reported. The script ends at validation without a packed checkpoint or integer inference measurement.

[Compare implementations](../calibration.md) · [Check the arithmetic](../checks/transforms.py)
