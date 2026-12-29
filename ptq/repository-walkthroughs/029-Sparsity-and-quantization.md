# Sparsity and quantization | Which operand is rounded before masking?

**Simla Burcu Harma, Ayan Chakraborty, Elizaveta Kostenok, Danila Mishin, Dongho Ha, Babak Falsafi, Martin Jaggi, Ming Liu, Yunho Oh, Suvinay Subramanian and Amir Yazdanbakhsh.** *Effective Interplay between Sparsity and Quantization: From Theory to Practice*, ICLR 2025. [Conference manuscript](https://openreview.net/pdf?id=wJv4AIt4sK#page=1) · [Local extracted text](https://openreview.net/pdf?id=wJv4AIt4sK) · [Pinned source tree](https://github.com/parsa-epfl/quantization-sparsity-interplay/tree/bed02bf39c79ae4523bb3de021643c6b95181d05)

The study asks whether separately measured errors from sparsity and quantization suffice to predict their joint effect. For input $x$ and weight row $w$, write $s$ for magnitude pruning, $q$ for quantization and $c$ for their composition on weights. The forward pass computes $\langle q(x),c(w)\rangle$. Only the weight is pruned. Exchanging $q$ and $s$ can change both the mask and the numerical values read by the multiply.

**Execution path.** [README.md, L16–L26](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/README.md#L16-L26) points to the language-model and vision launchers. This trace follows the OPT-125M HBFP8 quantize-then-prune training script through evaluation, then checks how the sparse-first scripts differ. The local snapshot is `ptq/codebases/collection/parsa-epfl/quantization-sparsity-interplay/bed02bf39c79ae4523bb3de021643c6b95181d05`. Source ranges are checked against Git objects, including the OPT script with a colon in its filename.

## 1. Choose the training recipe and target layers

**Main body.** [§4, p. 7](https://openreview.net/pdf?id=wJv4AIt4sK#page=7) distinguishes one-shot quantization of a sparsity-aware fine-tuned checkpoint ($S\to Q$) from fine-tuning with both transformations active ($Q\to S$). The language-model target is linear layers excluding embeddings and the output head. The paper takes dense FP32 as the reference.

**Released code.** The OPT launcher chooses `facebook/opt-125m`, 50% unstructured weight sparsity, blocks of 64 and seven mantissa bits. It rewrites a shared YAML file read by the model constructors. `num_format` enables the wrapper, while `sparsity_num_format` selects arithmetic inside it. [examples/pytorch/language-modeling/quantization_sparsity_scripts/opt-125-q-s-hbfp8-0.5.sh, L1–L23](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/quantization_sparsity_scripts/opt-125-q-s-hbfp8-0.5.sh#L1-L23) [examples/pytorch/language-modeling/quantization_sparsity_scripts/opt-125-q-s-hbfp8-0.5.sh, L25–L46](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/quantization_sparsity_scripts/opt-125-q-s-hbfp8-0.5.sh#L25-L46) [src/transformers/bfp/bfp_util.py, L8–L16](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_util.py#L8-L16)

[examples/pytorch/language-modeling/quantization_sparsity_scripts/opt-125-q-s-hbfp8-0.5.sh, L1–L6](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/quantization_sparsity_scripts/opt-125-q-s-hbfp8-0.5.sh#L1-L6)

```bash
sparsity_num_format=bfp
mantbits=7

sparsify=True
first='q'
sparsity_mode='unstructured'
```

The script requests three epochs, train and evaluation batches of eight, seed 14, a linear schedule and learning rate $10^{-4}$. The driver loads FP32 weights and groups WikiText-2 training tokens into chunks capped at 512 by default, copying IDs to labels. The model shifts the logits and labels for cross-entropy. [examples/pytorch/language-modeling/quantization_sparsity_scripts/opt-125-q-s-hbfp8-0.5.sh, L51–L69](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/quantization_sparsity_scripts/opt-125-q-s-hbfp8-0.5.sh#L51-L69) [examples/pytorch/language-modeling/run_opt.py, L378–L406](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/run_opt.py#L378-L406) [examples/pytorch/language-modeling/run_opt.py, L456–L486](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/run_opt.py#L456-L486) [examples/pytorch/language-modeling/run_opt.py, L505–L511](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/run_opt.py#L505-L511) [src/transformers/models/opt/modeling_opt.py, L996–L1005](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/models/opt/modeling_opt.py#L996-L1005)

[src/transformers/models/opt/modeling_opt.py, L170–L174](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/models/opt/modeling_opt.py#L170-L174)

```python
        elif self.bfp_args["sparsity_num_format"] in ["bfp", "int", "fp32"]:
            self.k_proj = BFPLinear(embed_dim, embed_dim, bias=bias, **self.bfp_args)
            self.v_proj = BFPLinear(embed_dim, embed_dim, bias=bias, **self.bfp_args)
            self.q_proj = BFPLinear(embed_dim, embed_dim, bias=bias, **self.bfp_args)
            self.out_proj = BFPLinear(embed_dim, embed_dim, bias=bias, **self.bfp_args)
```

The feed-forward projections follow the same dispatch. Embeddings and the head use ordinary modules. The attention score and probability-value products use `torch.bmm` directly, so the transformation is attached to the learned projections. [src/transformers/models/opt/modeling_opt.py, L325–L335](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/models/opt/modeling_opt.py#L325-L335) [src/transformers/models/opt/modeling_opt.py, L544–L550](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/models/opt/modeling_opt.py#L544-L550) [src/transformers/models/opt/modeling_opt.py, L859–L866](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/models/opt/modeling_opt.py#L859-L866) [src/transformers/models/opt/modeling_opt.py, L236–L236](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/models/opt/modeling_opt.py#L236-L236) [src/transformers/models/opt/modeling_opt.py, L280–L280](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/models/opt/modeling_opt.py#L280-L280)

## 2. Follow both operands into the linear operation

**Main body.** [§3.1, Theorems 3.5–3.7, p. 5](https://openreview.net/pdf?id=wJv4AIt4sK#page=5) distinguishes the tensor error of the two orders. Retaining a block maximum preserves the max-based quantization scale. Reversing the operations can create ties that change which elements pruning removes. [§3.2, Theorem 3.10, Eqs. 9–11, p. 6](https://openreview.net/pdf?id=wJv4AIt4sK#page=6) allows additional dot-product error in either order. It includes an interaction between activation quantization error and weight pruning error as well as the error specific to composing transformations on weights.

**Released code.** `BFPLinear` wraps `F.linear`. The linear path passes the input and weight without transposition and tags them separately. Bias is passed to the multiply outside these two transforms. [src/transformers/bfp/bfp_ops.py, L270–L287](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L270-L287) [src/transformers/bfp/bfp_ops.py, L151–L155](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L151-L155) [src/transformers/bfp/bfp_ops.py, L187–L200](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L187-L200)

[src/transformers/bfp/bfp_ops.py, L132–L139](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L132-L139)

```python
    if in_sparsity == True and identifier == 'in':
        sparsity = True
    elif w_sparsity == True and identifier == 'w':
        sparsity = True
    elif grad_sparsity == True and identifier == 'grad':
        sparsity = True
    else:
        sparsity = False
```

The script's flags leave input and gradient sparsity disabled. The weight sees the quantizer first and the mask is computed on the rounded values. The input sees quantization alone. [examples/pytorch/language-modeling/quantization_sparsity_scripts/opt-125-q-s-hbfp8-0.5.sh, L31–L42](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/quantization_sparsity_scripts/opt-125-q-s-hbfp8-0.5.sh#L31-L42)

[src/transformers/bfp/bfp_ops.py, L146–L149](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L146-L149)

```python
    else:
        quant_t = _quantize(t, sparsity_num_format, block_size, mant_bits, weight_mant_bits, sgd_update, epsilon, rounding_mode, device, identifier)
        sparse_t = _sparsify(quant_t, sparsity, sparsity_mode, device, N, M, sparsity_frac)
        return sparse_t
```

Changing `first` to `s` reverses the two weight operations. This switch describes the arithmetic inside a call. A paired experiment must also account for which training procedure produced the weights. [src/transformers/bfp/bfp_ops.py, L124–L144](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L124-L144)

## 3. Resolve the grid used before the mask

**Main body.** [§3, Definition 3.1 and Eqs. 1–2, p. 4](https://openreview.net/pdf?id=wJv4AIt4sK#page=4) defines a maximum-based block scale and gives INT as a particular nearest-rounding example. HBFP uses a shared exponent and a different rounding rule.

**Released code.** The formatter pads the final dimension with zeros to a multiple of 64, flattens into independent blocks and narrows back to the original width. For a block maximum $a$, the exponent is $e=\lceil\log_2(a+10^{-8})\rceil$ and the interval is $h=2^{e-7}$. The 15-bit weight setting enters only when `sgd_update` is true. Ordinary linear calls retain the seven-bit setting for both operands. [src/transformers/bfp/bfp_ops.py, L46–L59](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L46-L59) [src/transformers/bfp/bfp_ops.py, L104–L110](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L104-L110) [src/transformers/bfp/bfp_ops.py, L124–L127](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L124-L127) [src/transformers/bfp/bfp_ops.py, L29–L36](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L29-L36)

[src/transformers/bfp/bfp_ops.py, L38–L44](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L38-L44)

```python
    interval = torch.pow(2.0, exp-mant_bits)
    max_v = torch.pow(2.0, exp) - interval
    t = t/interval
    rounded = round_tensor(t, rounding_mode, device)
    rounded *=  interval
    
    return torch.min(torch.max(rounded, -max_v), max_v)
```

[src/transformers/bfp/bfp_ops.py, L20–L23](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L20-L23)

```python
def round_tensor(t, mode, device):
    if mode == rounding_modes.STOC:
        sampled = torch.rand(t.shape, device=device) - 0.5
        return sampled.add_(t).round()
```

Stochastic rounding adds uniform noise in $[-0.5,0.5)$ in grid units, rounds, then clips to $\pm(2^e-h)$. This routine does not inspect the training flag. The same choice can introduce fresh randomness at evaluation.

**INT variant.** The Llama INT8 launcher selects the same wrapper with `sparsity_num_format=int`. Its quantizer defaults to per-channel scales, using weight rows and, for rank-three inputs, features across batch and token positions. [examples/pytorch/language-modeling/quantization_sparsity_scripts/llama3-s-q-int8-0.5-inference.sh, L1–L15](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/quantization_sparsity_scripts/llama3-s-q-int8-0.5-inference.sh#L1-L15) [examples/pytorch/language-modeling/quantization_sparsity_scripts/llama3-s-q-int8-0.5-inference.sh, L19–L39](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/quantization_sparsity_scripts/llama3-s-q-int8-0.5-inference.sh#L19-L39) [src/transformers/models/llama/modeling_llama.py, L233–L235](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/models/llama/modeling_llama.py#L233-L235) [src/transformers/models/llama/modeling_llama.py, L314–L317](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/models/llama/modeling_llama.py#L314-L317) [src/transformers/bfp/bfp_ops.py, L111–L120](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L111-L120) [src/transformers/bfp/int_ops.py, L18–L50](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/int_ops.py#L18-L50)

[src/transformers/bfp/int_ops.py, L67–L71](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/int_ops.py#L67-L71)

```python
        self.scale = (xmax - xmin) / self.maxq
        if self.sym:
            self.zero = torch.full_like(self.scale, (self.maxq + 1) / 2)
        else:
            self.zero = torch.round(-xmin / self.scale)
```

For a channel with negative values and maximum absolute magnitude $a$, the symmetric branch uses $2a/255$ and zero point 128, then clamps to unsigned codes and rescales. Eq. 2 instead uses $a/127$. In a strictly nonnegative channel the code leaves the lower endpoint at zero while retaining the midpoint offset, which further changes the usable range. [src/transformers/bfp/int_ops.py, L54–L71](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/int_ops.py#L54-L71) [src/transformers/bfp/int_ops.py, L6–L8](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/int_ops.py#L6-L8)

## 4. Determine which values survive

**Main body.** [§3, Definition 3.2 and Eq. 3, p. 4](https://openreview.net/pdf?id=wJv4AIt4sK#page=4) keeps entries at or above the $N$th-largest magnitude within each group of $M$. [§4, p. 7](https://openreview.net/pdf?id=wJv4AIt4sK#page=7) also considers unstructured masks over the weight tensor.

**Released code.** The selected unstructured branch flattens a whole projection and masks the indices of its smallest half. [src/transformers/bfp/bfp_ops.py, L93–L102](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L93-L102)

[src/transformers/bfp/bfp_ops.py, L65–L69](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L65-L69)

```python
    temp = t.contiguous().view(1, -1)
    _, sparse_idx = torch.topk(torch.abs(temp), k=int(temp.shape[1]*sparsity_frac), dim=1, largest=False)
    zero_mask = torch.full(temp.shape, 1).to(device=device)
    zero_mask.scatter_(index=sparse_idx, dim=1, value=0)
    sparse_t = torch.where(zero_mask==0, 0, temp)
```

For structured sparsity, padding and grouping occur along the last dimension. The helper explicitly removes $M-N$ positions per group. The supplied FP32 OPT-6.7B script sets $N=2,M=4$, enables training and requests identity quantization through the inner format. [src/transformers/bfp/bfp_ops.py, L73–L91](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L73-L91) [examples/pytorch/language-modeling/quantization_sparsity_scripts/opt-6.7-fp32-2:4.sh, L1–L15](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/quantization_sparsity_scripts/opt-6.7-fp32-2:4.sh#L1-L15) [examples/pytorch/language-modeling/quantization_sparsity_scripts/opt-6.7-fp32-2:4.sh, L52–L62](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/quantization_sparsity_scripts/opt-6.7-fp32-2:4.sh#L52-L62) [src/transformers/bfp/bfp_ops.py, L104–L106](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L104-L106)

[src/transformers/bfp/bfp_ops.py, L84–L88](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L84-L88)

```python
    temp = t.contiguous().view(-1, M)
    _, sparse_idx = torch.topk(torch.abs(temp), k=(M - N), dim=1, largest=False)
    zero_mask = torch.full(temp.shape, 1).to(device=device)
    zero_mask.scatter_(index=sparse_idx, dim=1, value=0)
    sparse_t = torch.where(zero_mask==0, 0, temp)
```

A fixed number of selected indices resolves ties differently from a strict threshold, which would keep every value equal to the cutoff. An unstructured mask can also erase all values of a particular 64-entry block. Its scale-preservation argument must be interpreted on blocks with surviving values.

## 5. Follow gradients back to the trainable weight

**Main body.** [§4, p. 7](https://openreview.net/pdf?id=wJv4AIt4sK#page=7) specifies a fresh mask each iteration for joint fine-tuning.

**Released code.** The input autograd function computes the two transformed tensors on each forward call. Its backward passes both gradients through unchanged. The output autograd function returns the linear result unchanged but runs its incoming gradient through the formatter. [src/transformers/bfp/bfp_ops.py, L160–L190](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L160-L190)

[src/transformers/bfp/bfp_ops.py, L165–L170](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L165-L170)

```python
        def forward(ctx, x, w):
            return MxM_pre_processing(x, w, transpose, **bfp_args)

        @staticmethod
        def backward(ctx, grad_x, grad_w):
            return (grad_x, grad_w)
```

[src/transformers/bfp/bfp_ops.py, L180–L182](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L180-L182)

```python
        @staticmethod
        def backward(ctx, op_out_grad):
            return float_to_bfp_blocked(op_out_grad, **bfp_args, identifier='grad')
```

Thus a disabled `grad_sparsity` prevents masking the gradient, while HBFP rounding still applies to it. A weight masked for one forward can receive a gradient and re-enter the retained set later. The trainer steps the optimizer and saves the model. These BFP layers derive temporary operands from their parameters at call time, so the save path provides no evidence of packed HBFP values or a persistent pruning mask. [examples/pytorch/language-modeling/run_opt.py, L525–L547](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/run_opt.py#L525-L547) [src/transformers/trainer.py, L2201–L2205](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/trainer.py#L2201-L2205) [src/transformers/trainer.py, L2263–L2268](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/trainer.py#L2263-L2268) [src/transformers/bfp/bfp_ops.py, L278–L284](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L278-L284)

## 6. Check the sparse-first alternatives before comparing scores

**Main body.** [§4.1, p. 7](https://openreview.net/pdf?id=wJv4AIt4sK#page=7) compares orders under matched model, numerical format and sparsity settings.

**Released code.** The Llama HBFP6 inference launcher names an already fine-tuned checkpoint, `llama3-sparse-fn-unstr`. It sets `first='s'`, selects five mantissa bits and requests evaluation. The driver loads FP16. The BFP forward still recomputes the unstructured mask and performs rounding on each call. [examples/pytorch/language-modeling/quantization_sparsity_scripts/llama3-s-q-hbfp6-0.5-inference.sh, L1–L22](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/quantization_sparsity_scripts/llama3-s-q-hbfp6-0.5-inference.sh#L1-L22) [examples/pytorch/language-modeling/quantization_sparsity_scripts/llama3-s-q-hbfp6-0.5-inference.sh, L24–L45](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/quantization_sparsity_scripts/llama3-s-q-hbfp6-0.5-inference.sh#L24-L45) [examples/pytorch/language-modeling/quantization_sparsity_scripts/llama3-s-q-hbfp6-0.5-inference.sh, L50–L60](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/quantization_sparsity_scripts/llama3-s-q-hbfp6-0.5-inference.sh#L50-L60) [examples/pytorch/language-modeling/run_llama.py, L392–L398](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/run_llama.py#L392-L398) [examples/pytorch/language-modeling/run_llama.py, L504–L505](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/run_llama.py#L504-L505) [examples/pytorch/language-modeling/run_llama.py, L554–L555](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/run_llama.py#L554-L555)

[src/transformers/bfp/bfp_ops.py, L141–L144](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_ops.py#L141-L144)

```python
    if first == 's':
        sparse_t = _sparsify(t, sparsity, sparsity_mode, device, N, M, sparsity_frac)
        quant_t = _quantize(sparse_t, sparsity_num_format, block_size, mant_bits, weight_mant_bits, sgd_update, epsilon, rounding_mode, device, identifier)
        return quant_t
```

The OPT MXFP8 inference example sets structured 2:4 despite a checkpoint name ending in `unstr`. It instantiates a different class. That class replaces the weight with a masked parameter on the first forward, then delegates to an external MX implementation. Its argument extraction omits the order switch. [examples/pytorch/language-modeling/quantization_sparsity_scripts/opt-125-s-q-mxfp8-0.5-inference.sh, L1–L21](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/quantization_sparsity_scripts/opt-125-s-q-mxfp8-0.5-inference.sh#L1-L21) [examples/pytorch/language-modeling/quantization_sparsity_scripts/opt-125-s-q-mxfp8-0.5-inference.sh, L37–L48](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/quantization_sparsity_scripts/opt-125-s-q-mxfp8-0.5-inference.sh#L37-L48) [examples/pytorch/language-modeling/quantization_sparsity_scripts/opt-125-s-q-mxfp8-0.5-inference.sh, L53–L63](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/quantization_sparsity_scripts/opt-125-s-q-mxfp8-0.5-inference.sh#L53-L63) [src/transformers/models/opt/modeling_opt.py, L162–L169](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/models/opt/modeling_opt.py#L162-L169) [src/transformers/bfp/bfp_util.py, L18–L35](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/bfp_util.py#L18-L35) [src/transformers/bfp/mx_layers.py, L16–L39](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/mx_layers.py#L16-L39)

[src/transformers/bfp/mx_layers.py, L50–L58](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/src/transformers/bfp/mx_layers.py#L50-L58)

```python
    def forward(self, inputs):
        if self.sparsity:
            if not self.sparsity_init:
                if self.sparsity_mode == "structured":
                    self.weight = torch.nn.Parameter(_structured_N_M_sparsity(self.weight, self.device, self.N, self.M))
                else:
                    self.weight = torch.nn.Parameter(_unstructured_sparsity(self.weight, self.device, self.sparsity_frac))
                self.sparsity_init = True
        return super().forward(inputs)
```

Neither inference example is a matched inverse of the OPT-125M HBFP8 training command. A numerical order comparison would require matching the checkpoint history, format, mask granularity and evaluation settings.

## 7. Separate model perplexity from the orthogonality threshold

**Main body.** [§3.2, Definition 3.11, Eq. 12, p. 6](https://openreview.net/pdf?id=wJv4AIt4sK#page=6) gives the threshold $E_Q+E_S-E_{\mathrm{dense}}$ for an evaluation metric $E$. This is a model-level comparison. [§4.3, p. 9](https://openreview.net/pdf?id=wJv4AIt4sK#page=9) separately probes feed-forward output differences at individual layers.

**Released code.** OPT evaluation tokenizes the WikiText-2 test split, keeps complete contexts of the model's maximum position length, captures first-layer inputs, replays blocks and evaluates shifted cross-entropy after the final projections. [examples/pytorch/language-modeling/run_opt.py, L514–L515](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/run_opt.py#L514-L515) [examples/pytorch/language-modeling/run_opt.py, L561–L562](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/run_opt.py#L561-L562) [examples/pytorch/language-modeling/run_opt.py, L218–L257](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/run_opt.py#L218-L257) [examples/pytorch/language-modeling/run_opt.py, L268–L303](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/run_opt.py#L268-L303)

[examples/pytorch/language-modeling/run_opt.py, L304–L307](https://github.com/parsa-epfl/quantization-sparsity-interplay/blob/bed02bf39c79ae4523bb3de021643c6b95181d05/examples/pytorch/language-modeling/run_opt.py#L304-L307)

```python
        neg_log_likelihood = loss.float() * model.seqlen
        nlls.append(neg_log_likelihood)
    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * model.seqlen))
    print(f"Perplexity: {ppl.item():3f}")
```

The equal sequence lengths cancel in the normalization. The result is the exponential of the mean of the per-context mean losses. Computing Eq. 12 still requires the dense and single-method runs. This evaluator does not collect the paired feed-forward residuals of §4.3.

**Verification boundary.** This static reading covers the pinned language-model paths above. It does not verify external MX arithmetic, sparse checkpoint provenance, vision experiments, measured accuracy or runtime. No training, model loading or downloaded script was executed.
