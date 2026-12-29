# LATMiX | What is learned before GPTQ starts?

**Ofir Gordon, Lior Dikstein, Arnon Netzer, Idan Achituve and Hai Victor Habi.** *LATMiX: Learnable Affine Transformations for Microscaling Quantization of LLMs*, ICML 2026. [Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf) · [Archived text](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf) · [Pinned source](https://github.com/arm-research/AAIR-LATMiX/tree/9706ef347756d59da76939ab9052f4a0360233e4)

The Llama recipe learns affine changes of coordinates while simulating activation quantization. It then fixes the corresponding changes to the weights and runs GPTQ. Two numerical choices matter even before error compensation starts. The training penalty pulls each diagonal magnitude toward one, and the MXFP4 quantizer modifies the power-of-two scale in the paper's introductory definition.

**Source boundary.** The checkout is `ptq/codebases/git-clones/arm-research/AAIR-LATMiX/HEAD` at commit `9706ef347756d59da76939ab9052f4a0360233e4`. This trace resolves the Llama GPTQ wrapper listed at [README.md, L127–L137](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/README.md#L127-L137), assuming no shell overrides. The RTN wrapper selects a different second stage ([scripts/run_llama_rtn.sh, L31–L41](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/scripts/run_llama_rtn.sh#L31-L41)).

## 1. Resolve the two stages and calibration inputs

**Main body.** Definition 3.1 ([p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=3)) permits an invertible linear map and a translation. The layerwise MSE analysis motivates the design. Sections 3.2 and 5.1 ([p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=5), [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=6), [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=7), [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=8)) describe learning the transforms by distillation on 256 WikiText-2 examples before blockwise GPTQ, with MX groups of 32.

[scripts/run_llama_gptq.sh, L4–L15](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/scripts/run_llama_gptq.sh#L4-L15) · commit `9706ef347756d59da76939ab9052f4a0360233e4`

```bash
MODEL_NAME="${MODEL_NAME:-meta-llama/Llama-3.2-1B}"
CALIBRATION_DATASET="${CALIBRATION_DATASET:-wikitext2}"
N_SAMPLES="${N_SAMPLES:-256}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MAX_STEPS="${MAX_STEPS:-1000}"
LEARNING_RATE="${LEARNING_RATE:-1e-5}"
WARMUP_ITERS="${WARMUP_ITERS:-10}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.05}"
LOSS_T="${LOSS_T:-1.5}"
MATRIX_INIT="${MATRIX_INIT:-hadamard}"
REG_LAMBDA="${REG_LAMBDA:-1e-1}"
LR_GAMMA="${LR_GAMMA:-5e-03}"
```

The wrapper enables MXFP4 on both sides and learned affine R1 and R2 ([scripts/run_llama_gptq.sh, L19–L26](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/scripts/run_llama_gptq.sh#L19-L26)). Its remaining flags materially expand the trainable parameters.

[scripts/run_llama_gptq.sh, L34–L41](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/scripts/run_llama_gptq.sh#L34-L41) · commit `9706ef347756d59da76939ab9052f4a0360233e4`

```bash
  --ptq_alg gptq \
  --batch_size "${BATCH_SIZE}" \
  --learn_gamma \
  --lr_gamma "${LR_GAMMA}" \
  --wiki_test \
  --r2_per_head \
  --eval_tasks "${EVAL_TASKS_ARRAY[@]}" \
  --device "${DEVICE}"
```

The parser defaults to BF16, seed zero, 1,024-token calibration samples, symmetric min/max quantization, natural GPTQ order and a 0.01 damping ratio ([arg_handler.py, L50–L67](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/arg_handler.py#L50-L67), [arg_handler.py, L117–L122](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/arg_handler.py#L117-L122)). The command enters [main.py, L45–L60](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/main.py#L45-L60) and dispatches through [quantization/model_quantization.py, L32–L48](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/model_quantization.py#L32-L48). Calibration uses the **training** split, joined with blank lines and tokenized as one stream. Seeded random starts can advance to the next available beginning-of-sequence token. The resulting 1,024-token windows may overlap ([data_loading.py, L161–L175](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/data_loading.py#L161-L175), [data_loading.py, L189–L215](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/data_loading.py#L189-L215), [data_loading.py, L247–L259](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/data_loading.py#L247-L259)). Despite the loader's docstring, the explicit call at [data_loading.py, L262–L286](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/data_loading.py#L262-L286) does not use `wiki_test` to choose the calibration split.

The GPTQ runner collects the first decoder block's original positional and keyword arguments before replacing any modules ([quantization/quantization_flows/gptq.py, L337–L360](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantization_flows/gptq.py#L337-L360)). The same sample list supplies the teacher and student training data later, consistent with Appendix D ([p. 19](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=19)).

## 2. Locate the three transforms

**Main body.** Section 3.2 ([p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=5)) distinguishes global T1, local T2 in attention and online T3 in the feed-forward layer. The code names the first two R1 and R2. The parser selects a single full R1 matrix, block-diagonal initialization and added noise ([arg_handler.py, L70–L84](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/arg_handler.py#L70-L84), [arg_handler.py, L191–L212](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/arg_handler.py#L191-L212)).

[quantization/transforms/transforms_builder.py, L22–L35](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/transforms/transforms_builder.py#L22-L35) · commit `9706ef347756d59da76939ab9052f4a0360233e4`

```python
    if opt_config.single_transform_matrix:
        print("Using single shared learned transform matrix for all layers.")

        return build_transform(transform_class=quant_config.transform_class_r1,
                               block_size=model.config.hidden_size,
                               num_blocks=1,
                               init=quant_config.matrix_init,
                               parametrization=opt_config.mat_param,
                               block_diag_init=opt_config.block_diag_init,
                               divide_num_blocks=model.config.hidden_size // group_size,
                               divide_block_size=group_size,
                               device=device,
                               dtype=model.config.torch_dtype,
                               add_rand_noise=opt_config.add_rand_noise)
```

The primary group size comes from the MX format and resolves to 32 ([quantization/utils/helpers.py, L53–L93](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/utils/helpers.py#L53-L93), [quantization/format_spec.py, L78–L89](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/format_spec.py#L78-L89), [constants.py, L41–L41](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/constants.py#L41-L41)). The initializer applies normalized Hadamard transforms to identity matrices. It assembles these blocks and adds Gaussian noise with standard deviation 0.001 outside the blocks ([quantization/transforms/matrix.py, L35–L42](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/transforms/matrix.py#L35-L42), [quantization/transforms/transforms.py, L138–L165](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/transforms/transforms.py#L138-L165)). The learned matrix is dense. Its initial value need only be approximately orthogonal.

Each decoder block gets a new R2 on the value output and the inverse side of the attention output projection ([quantization/transforms/transforms_builder.py, L48–L61](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/transforms/transforms_builder.py#L48-L61), [quantization/transforms/transforms_builder.py, L97–L104](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/transforms/transforms_builder.py#L97-L104), [quantization/quantization_flows/gptq.py, L373–L405](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantization_flows/gptq.py#L373-L405)). With `--r2_per_head` the code creates one head-width matrix per **key/value head** and repeats each matrix across its associated query heads ([quantization/transforms/transforms.py, L160–L189](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/transforms/transforms.py#L160-L189)). The translation is a separate zero-initialized parameter ([quantization/transforms/transforms.py, L327–L329](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/transforms/transforms.py#L327-L329)).

T3 defaults to a grouped Hadamard transform at the resolved group size ([quantization/transforms/transforms_builder.py, L66–L94](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/transforms/transforms_builder.py#L66-L94), [quantization/transforms/transforms.py, L345–L355](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/transforms/transforms.py#L345-L355)). In the Llama MLP the name `t2` below denotes the down-projection input transform, i.e. the paper's T3.

[quantization/quantized_modules/llama_utils.py, L84–L91](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantized_modules/llama_utils.py#L84-L91) · commit `9706ef347756d59da76939ab9052f4a0360233e4`

```python
        x = self.act_fn(gate) * up
        # Get down projection output
        t2 = self._down_in_transform() if self._down_in_transform is not None else None
        res_out = self._residual_out_transform() if self._residual_out_transform is not None else None
        if t2 is not None:
            x = t2(x)
        down = self.down_proj(x, t2, out_transform=res_out)
        return down
```

## 3. Construct the inverse and account for the bias

The default matrix parameterization resolves to the LU class ([arg_handler.py, L73–L76](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/arg_handler.py#L73-L76), [quantization/transforms/transforms.py, L46–L50](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/transforms/transforms.py#L46-L50)). It factors an FP32 initializer and retains the permutation and signs of the upper diagonal as buffers, with trainable lower and strictly upper parts and log magnitudes ([quantization/transforms/matrix.py, L138–L173](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/transforms/matrix.py#L138-L173)).

[quantization/transforms/matrix.py, L188–L195](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/transforms/matrix.py#L188-L195) · commit `9706ef347756d59da76939ab9052f4a0360233e4`

```python
        L = self.l.to(device=device, dtype=torch.float32) * l_mask + eye

        diag_u = sign_s * torch.exp(self.log_s.to(device=device, dtype=torch.float32))
        U_strict = self.u.to(device=device, dtype=torch.float32) * l_mask.t()
        U = U_strict + torch.diag(diag_u)

        W = P @ (L @ U)
        return W.to(dtype=self._forward_dtype)
```

This implements Eq. (5) ([p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=5)). The inverse path promotes the composed forward matrix to FP32, inverts it, casts back and returns the transpose ([quantization/transforms/matrix.py, L197–L215](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/transforms/matrix.py#L197-L215)). The optional QR class exponentiates the skew part and uses a positive exponential diagonal ([quantization/transforms/matrix.py, L298–L330](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/transforms/matrix.py#L298-L330)). In isolation that parameterization has positive determinant. The main body's broader claim about spanning all invertible matrices in Eq. (6) would also require a way to represent negative orientation.

The original attention and MLP normalization gains are copied and folded into the input columns of Q/K/V and gate/up weights ([quantization/set_block_utils.py, L16–L46](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/set_block_utils.py#L16-L46), [quantization/quantized_modules/model_utils.py, L92–L101](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantized_modules/model_utils.py#L92-L101), [quantization/quantized_modules/model_utils.py, L163–L194](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantized_modules/model_utils.py#L163-L194)). The wrappers reset their norm gains to ones ([quantization/quantized_modules/model_utils.py, L222–L229](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantized_modules/model_utils.py#L222-L229)) and transform the incoming residual **before** normalizing it.

[quantization/quantized_modules/model_utils.py, L233–L243](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantized_modules/model_utils.py#L233-L243) · commit `9706ef347756d59da76939ab9052f4a0360233e4`

```python
        t = self._in_transform() if self._in_transform is not None else None
        if t is not None and not self._disable_transform:
            if hasattr(t, "bias") and t.bias is not None:
                if self._inv_t:
                    x = t(x, inv_t=True) + t.bias.to(device=x.device, dtype=x.dtype)
                else:
                    x = t(x) + t.bias.to(device=x.device, dtype=x.dtype)
            else:
                x = t(x, inv_t=True) if self._inv_t else t(x)

        y = self.norm(x)
```

With row inputs `xA + v`, the matching projection uses `W A⁻ᵀ` and subtracts the transformed weight times `v` from its bias ([quantization/qlinear.py, L90–L113](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/qlinear.py#L90-L113)). The wrapper allocates a bias even for a formerly bias-free linear layer ([quantization/qlinear.py, L62–L72](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/qlinear.py#L62-L72)). A general affine map changes the RMS normalization in between these operations. Section 3.2 ([p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=6)) therefore treats output agreement as an optimization objective.

The attention branch incorporates the forward R2 into the value projection and reverses it at the output projection ([quantization/quantized_modules/llama_utils.py, L182–L194](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantized_modules/llama_utils.py#L182-L194), [quantization/quantized_modules/llama_utils.py, L218–L228](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantized_modules/llama_utils.py#L218-L228), [quantization/qlinear.py, L125–L151](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/qlinear.py#L125-L151)). One ordering detail deserves a check on grouped-query models.

[quantization/qlinear.py, L29–L32](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/qlinear.py#L29-L32) · commit `9706ef347756d59da76939ab9052f4a0360233e4`

```python
def _repeat_bias_term(bias_term, output_size=None, dim_size=None, repeat_factor=None):
    if repeat_factor is None:
        repeat_factor = output_size // dim_size
    return bias_term.repeat(repeat_factor)
```

At [quantization/qlinear.py, L105–L113](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/qlinear.py#L105-L113) the per-head bias correction repeats the entire concatenated bias vector. The matrix builder repeats each head separately ([quantization/transforms/transforms.py, L176–L187](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/transforms/transforms.py#L176-L187)). For two KV heads and two query heads per KV head, those orders are `[a,b,a,b]` and `[A,A,B,B]`. Distinct learned head translations can therefore be paired with the wrong matrix even when the shapes agree. Zero initial biases mask this distinction.

## 4. Fit a student with quantized activations

The GPTQ runner builds its training blocks with activation quantizers and no weight quantizer.

[quantization/quantization_flows/gptq.py, L393–L401](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantization_flows/gptq.py#L393-L401) · commit `9706ef347756d59da76939ab9052f4a0360233e4`

```python
            block_bundle = build_quantized_block_bundle(
                model=model,
                block=block,
                block_idx=block_idx,
                weight_quantizer_kwargs=None,
                act_quantizer_kwargs=act_quantizer_kwargs,
                transform_bundle=transform_bundle,
                residual_out_transform=None,
            )
```

The code freezes the base parameters, opens the R1 and R2 parameters for training, and also enables the new normalization gains because the script requests `--learn_gamma` ([transform_optimization/lifecycle.py, L22–L49](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/transform_optimization/lifecycle.py#L22-L49)). The gain group receives learning rate 0.005, the transform groups 0.00001. All are optimized by AdamW ([transform_optimization/optimizer_prepare.py, L49–L78](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/transform_optimization/optimizer_prepare.py#L49-L78)). The scheduler interprets `warmup_iters=10` as a percentage of the 1,000 steps. That gives 100 linear warmup steps before cosine decay ([transform_optimization/optimizer_prepare.py, L9–L23](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/transform_optimization/optimizer_prepare.py#L9-L23)), matching Appendix D ([p. 19](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=19)).

By default an unmodified teacher is loaded separately. The output-distillation path supports precomputation, so the runner caches full teacher logits on CPU and pairs them with samples in a nonshuffled loader ([transform_optimization/lifecycle.py, L7–L19](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/transform_optimization/lifecycle.py#L7-L19), [quantization/quantization_flows/gptq.py, L434–L465](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantization_flows/gptq.py#L434-L465), [transform_optimization/loss_funcs.py, L155–L170](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/transform_optimization/loss_funcs.py#L155-L170), [transform_optimization/teacher_precompute.py, L62–L110](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/transform_optimization/teacher_precompute.py#L62-L110)). The student runs in evaluation mode with gradients enabled, cycling over batches of eight ([transform_optimization/train_transform.py, L175–L210](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/transform_optimization/train_transform.py#L175-L210)).

[transform_optimization/loss_funcs.py, L23–L28](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/transform_optimization/loss_funcs.py#L23-L28) · commit `9706ef347756d59da76939ab9052f4a0360233e4`

```python
    kl_per_token = (t ** 2) * F.kl_div(
        q_logp.view(B * T, V),
        float_logp.view(B * T, V),
        log_target=True,
        reduction="none",
    ).sum(dim=-1)  # sum over vocab → [B*T]
```

The log probabilities on both sides use temperature 1.5. The log-target convention computes KL from teacher to student. The implementation multiplies by temperature squared, sums over the vocabulary and averages only positions whose input ID differs from the padding ID ([transform_optimization/loss_funcs.py, L13–L36](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/transform_optimization/loss_funcs.py#L13-L36), [transform_optimization/loss_funcs.py, L213–L218](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/transform_optimization/loss_funcs.py#L213-L218)). This supplies the distillation term of Eqs. (8)–(9) ([p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=6)).

**A different regularizer.** Equation (7) ([p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=5)) penalizes deviation of the product of absolute diagonal entries from one. Page 6 describes squaring the sum of their logs as a stable alternative. The training loop collects the log-diagonal parameters inside each transform and does the following.

[transform_optimization/train_transform.py, L212–L224](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/transform_optimization/train_transform.py#L212-L224) · commit `9706ef347756d59da76939ab9052f4a0360233e4`

```python
        reg_loss = 0
        for s in shared_learned_transforms:
            log_s_params = _collect_log_scale_params(s)
            if log_s_params:
                log_s_tensor = torch.cat([p.view(-1) for p in log_s_params])
                s = torch.exp(log_s_tensor)
                reg = opt_config.reg_lambda * ((s - 1.0) ** 2).mean()
            else:
                reg = 0.0
            reg_loss = reg_loss + reg

        err_loss = loss.item()
        total_loss = loss + reg_loss
```

The released penalty sums per-transform means of `(|sᵢ| − 1)²`. A pair with magnitudes 2 and 1/2 has product one and zero log-sum, so both main-text objectives vanish. The implemented mean is `(1 + 0.25)/2 = 0.625` before multiplying by 0.1. This penalizes compensating stretches and contractions too. Appendix D.1 ([p. 19](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=19), [p. 20](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=20)) describes individual diagonal stabilization, closer to this implementation.

The loop clears transform caches before each student forward and steps optimizers after backward ([transform_optimization/train_transform.py, L204–L210](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/transform_optimization/train_transform.py#L204-L210), [transform_optimization/train_transform.py, L229–L256](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/transform_optimization/train_transform.py#L229-L256)). The LU class caches its composed matrix and inverse until a reset ([quantization/transforms/matrix.py, L197–L222](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/transforms/matrix.py#L197-L222)). Freezing the transforms and calling LU's empty `remove_parametrizations` method do not explicitly clear those caches ([transform_optimization/lifecycle.py, L52–L67](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/transform_optimization/lifecycle.py#L52-L67), [quantization/quantization_flows/gptq.py, L483–L507](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantization_flows/gptq.py#L483-L507), [quantization/transforms/transforms.py, L278–L285](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/transforms/transforms.py#L278-L285)). Consequently the first GPTQ pass can reuse matrices composed before the final optimizer step. A runtime comparison with freshly recomposed matrices would resolve the numerical effect.

## 5. Calculate the actual MXFP4 grid

**Main body.** Equation (1) ([p. 2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=2)) defines a block scale of `2^(floor(log₂ m) − rmax)` for maximum absolute value `m`. The selected symmetric range is [−6, 6] and the initial min/max computation gives `m/6` ([quantization/quant_ops.py, L22–L28](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quant_ops.py#L22-L28), [quantization/quantizer.py, L99–L113](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantizer.py#L99-L113)).

[quantization/format_spec.py, L78–L89](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/format_spec.py#L78-L89) · commit `9706ef347756d59da76939ab9052f4a0360233e4`

```python
    QuantFormat.MXFP4: QuantFormatSpec(
        bits=4,
        family="float",
        default_group_size=constants.MXFP_GROUP_SIZE,
        scale_precision=ScalePrecision.E8M0,
        qmax=6,
        exponent_bits=2,
        mantissa_bits=1,
        e8m0_scale_multiplier=6.0,
        e8m0_scale_divisor=0.75,
        e8m0_emax=2,
    ),
```

[quantization/quantizer.py, L180–L190](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantizer.py#L180-L190) · commit `9706ef347756d59da76939ab9052f4a0360233e4`

```python
        elif self.scale_precision == ScalePrecision.E8M0:
            if self.format_spec.e8m0_scale_multiplier is not None:
                scales = (
                    cast_to_e8m0(
                        self.format_spec.e8m0_scale_multiplier * scales,
                        ebits=8,
                        emax=self.format_spec.e8m0_emax,
                        rounding=self.format_spec.e8m0_rounding,
                    )
                    / self.format_spec.e8m0_scale_divisor
                )
```

The multiplier restores `m` before exponent extraction. The implementation floors the exponent, clamps it and subtracts two ([quantization/format_spec.py, L22–L25](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/format_spec.py#L22-L25), [quantization/quant_ops.py, L123–L137](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quant_ops.py#L123-L137)). It then divides by 0.75. Away from clipping and ignoring finite-precision effects, the effective scale is **4/3 times the introductory equation's scale**. For `m=4` the equation yields 1 and this path yields 4/3. A value of 4 is represented by code magnitude 3 on the latter grid.

The thresholds at [quantization/quant_ops.py, L88–L105](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quant_ops.py#L88-L105) implement signed E2M1 with maximum magnitude six. The student uses a straight-through derivative for the decoded output.

[quantization/quant_ops.py, L107–L111](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quant_ops.py#L107-L111) · commit `9706ef347756d59da76939ab9052f4a0360233e4`

```python
def quantize_dequantize_fp4(x: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor, q_min: int, q_max: int):
    xq = dequantize_fp4(quantize_fp4(x, scales, zeros, q_min, q_max), scales, zeros)
    # return x + (xq - x).detach()
    xq.sub_(x)
    return x + xq.detach()
```

Activation scales are fitted from the current input to each linear call. The quantize-dequantize path then feeds floating values to `F.linear` ([quantization/qlinear.py, L169–L190](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/qlinear.py#L169-L190), [quantization/quantizer.py, L222–L229](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantizer.py#L222-L229)). The same helper supplies reconstructed weights during GPTQ, where the group scales are fixed before the column loop.

## 6. Freeze the parameters and run GPTQ

The wrapper omits `--fold_forward_transform`. The optional model-wide fold returns immediately ([arg_handler.py, L81–L84](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/arg_handler.py#L81-L84), [quantization/quantized_modules/folding_utils.py, L189–L217](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantized_modules/folding_utils.py#L189-L217)). This matters for the paper's folding discussion on [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gordon26b/gordon26b.pdf#page=5). The traced model retains the pre-normalization R1 applications and online T3. Local inverse and value-side transforms are still materialized in projection weights and biases.

[quantization/quantization_flows/gptq.py, L509–L521](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantization_flows/gptq.py#L509-L521) · commit `9706ef347756d59da76939ab9052f4a0360233e4`

```python
            gptq_handles, hooks = _set_gptq_handles(block, weight_quantizer_kwargs, quant_config)

            for inp_args, inp_kwargs in zip(input_args, input_kwargs):
                with torch.no_grad():
                    block(*to(inp_args, device=device), **to(inp_kwargs, device=device))
            for hook in hooks.values():
                hook.remove()

            from quantization.utils.helpers import fix_block_parametrization_from_block
            fix_block_parametrization_from_block(block, quantize_weights=False, remove_parametrization=False)

            _sync_qlinear_state(block)
            _run_gptq(block, gptq_handles, quant_config, input_args, input_kwargs, device)
```

The projection hooks observe `inp[0]`, the tensor entering each `QLinear` before its internal activation rounding ([quantization/quantization_flows/gptq.py, L247–L271](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantization_flows/gptq.py#L247-L271)). The Gram update flattens token positions but normalizes by the accumulated batch dimension ([quantization/quantization_flows/gptq.py, L88–L121](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantization_flows/gptq.py#L88-L121)). For these equal-length examples the normalization differs from a token mean only by a common factor. The runner then copies transformed weights and biases in place without another rounding pass and disables the live weight transforms ([quantization/qlinear.py, L192–L227](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/qlinear.py#L192-L227), [quantization/quantization_flows/gptq.py, L274–L279](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantization_flows/gptq.py#L274-L279)).

The GPTQ handle uses 128-column update blocks. It computes all 32-element group scales on the fixed weight matrix before any error updates and keeps original column order ([quantization/quantization_flows/gptq.py, L56–L78](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantization_flows/gptq.py#L56-L78), [quantization/quantization_flows/gptq.py, L150–L181](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantization_flows/gptq.py#L150-L181)). The inverse routine isolates all-zero weight columns, adds 1% of the mean Gram diagonal and attempts an upper Cholesky factor of the inverse.

[quantization/quantization_flows/gptq.py, L225–L230](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantization_flows/gptq.py#L225-L230) · commit `9706ef347756d59da76939ab9052f4a0360233e4`

```python
        try:
            H = inv_sym(H)
            H_inv_cho = torch.linalg.cholesky(H, upper=True)
        except:
            H_inv_cho = torch.eye(self.d_col, device=H.device, dtype=torch.float32)
        return H_inv_cho
```

An exception in this factorization silently substitutes an identity. In that branch the off-diagonal compensation vanishes. With a successful nontrivial factor, the following update also modifies later columns and later blocks.

[quantization/quantization_flows/gptq.py, L187–L199](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantization_flows/gptq.py#L187-L199) · commit `9706ef347756d59da76939ab9052f4a0360233e4`

```python
                if self.quantization_order == QuantizationOrder.ACTIVATION:
                    g_idx = group_idx[c1 + i]
                else:
                    g_idx = (c1 + i) // group_size

                w_q = self.quantizer(w_ci, scales[:, g_idx], zeros[:, g_idx])
                w[:, c1 + i] = w_q
                # Update subsequent weight
                err = (w_ci - w_q) / d
                w_blk[:, i:].addr_(err, H_inv_cho_blk[i, i:], alpha=-1)
                errs[:, i] = err
            # 3) Update the weights after block
            w[:, c2:].addmm_(errs, H_inv_cho[c1:c2, c2:], alpha=-1)
```

## 7. Identify what is evaluated and saved

[quantization/quantization_flows/gptq.py, L282–L289](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantization_flows/gptq.py#L282-L289) · commit `9706ef347756d59da76939ab9052f4a0360233e4`

```python
def _run_gptq(block, gptq_handles, quant_config, input_args, input_kwargs, device):
    for layer_name, gptq_handle in gptq_handles.items():
        dequantized_qweight, qweight, scales = gptq_handle.quantize()
        orig_weight = gptq_handle.layer.weight
        with torch.no_grad():
            relative_mse_error = get_relative_mse_error(dequantized_qweight.float(), orig_weight.float(), gptq_handle.H)
        print(f"[{layer_name:16}]: Relative MSE error: {relative_mse_error.item():.2e}")
        gptq_handle.layer.weight.data = dequantized_qweight
```

The decoder block is rerun with reconstructed weights and the resulting hidden states replace the inputs to the next block ([quantization/quantization_flows/gptq.py, L292–L303](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantization_flows/gptq.py#L292-L303)). This is sequential across decoder blocks. Within a block, all projection statistics were gathered before the individual GPTQ updates.

The local `qweight` starts as `None` and this path returns decoded weights alongside scales ([quantization/quantization_flows/gptq.py, L157–L161](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantization_flows/gptq.py#L157-L161), [quantization/quantization_flows/gptq.py, L202–L209](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantization_flows/gptq.py#L202-L209)). The model-level dictionaries initialized at [quantization/quantization_flows/gptq.py, L326–L327](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantization_flows/gptq.py#L326-L327) are returned at [quantization/quantization_flows/gptq.py, L528–L531](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/quantization/quantization_flows/gptq.py#L528-L531) without collecting a packed checkpoint. Evaluation uses the modified in-memory model. WikiText validation and test perplexity and the selected zero-shot harness tasks are separate calls ([evaluate/model_eval.py, L60–L102](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/evaluate/model_eval.py#L60-L102), [evaluate/language/wikitext2_eval.py, L192–L211](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/evaluate/language/wikitext2_eval.py#L192-L211), [evaluate/language/wikitext2_eval.py, L259–L281](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/evaluate/language/wikitext2_eval.py#L259-L281)). The normal output is a YAML report ([main.py, L97–L119](https://github.com/arm-research/AAIR-LATMiX/blob/9706ef347756d59da76939ab9052f4a0360233e4/main.py#L97-L119)). There is no paired packed-model export and reload in this recipe.

**Verification limits.** This is a static source comparison of the Llama LU/GPTQ route. The scale and regularizer examples are independent arithmetic. No downloaded code, training, model evaluation or kernel timing was run. The learned head translations, final cache contents, factorization success and task scores remain unverified.
