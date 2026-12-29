# QuaRot | Which rotations disappear into the weights and which run on every token?

**Saleh Ashkboos, Amirkeivan Mohtashami, Maximilian L. Croci, Bo Li, Pashmina Cameron, Martin Jaggi, Dan Alistarh, Torsten Hoefler and James Hensman.** *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs*, NeurIPS 2024. [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf) · [Local manuscript](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf)

QuaRot changes the hidden coordinate system of a pretrained decoder so that individual features have less influence on the quantization range. It preserves the floating computation by matching changes on adjacent weights or on both operands of an attention product. The remaining online transforms precede rounding. [§4, pp. 4–7](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=4) separates these graph changes from the choice of weight solver, dynamic activation rounding and KV storage.

**Execution paths.** [spcl/QuaRot at `5008669b08c1f11f9b64d52d16fddd47ca754c5a`](https://github.com/spcl/QuaRot/tree/5008669b08c1f11f9b64d52d16fddd47ca754c5a) contains a [simulated quantization recipe](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/README.md#L32-L38) and a [separate packed Llama converter](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/checkpoint_utils/quantize_llama_checkpoint.py#L11-L26). The local checkout is `ptq/codebases/QuaRot`. The first path supports a trace through GPTQ and simulated evaluation. The second exposes the deployed data types and cache operations. Its default GPTQ dispatch contains a source-level blocker described in §6 below.

[fake_quant/README.md, L37–L37](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/README.md#L37-L37) · commit `5008669b08c1f11f9b64d52d16fddd47ca754c5a`

```bash
/bin/python main.py --model meta-llama/Llama-2-7b-hf  --rotate --a_bits 4 --v_bits 4 --k_bits 4 --w_bits 4 --w_clip
```

## 1. Resolve the example before interpreting “four bits”

**Main body.** [§4, Stages 2a–2c and §5 setup, pp. 6–7](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=7) specify GPTQ or nearest-rounded symmetric per-output weights, symmetric per-token inputs clipped by 0.9, and asymmetric KV groups of 128 clipped by 0.95. Queries remain in FP16 in attention.

**Released code.** [The simulated driver](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/main.py#L19-L45) sets the seed and applies rotation before attaching activation wrappers. [The weight defaults](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/utils.py#L109-L131) plus the command above choose GPTQ with clipping. The [activation](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/utils.py#L86-L105) and [KV defaults](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/utils.py#L135-L153) leave their respective clip ratios at 1.0 and use symmetric quantization with group size $-1$.

| Quantity | Main-body setup | Simulated README command | Packed converter and model defaults |
|---|---|---|---|
| Projection weights | Symmetric per output, clipping search | GPTQ with clipping search | GPTQ selected, clipping off |
| Projection inputs | Symmetric per token, 0.9 | Symmetric per token, 1.0 | Symmetric per token, 1.0 |
| K and V | Asymmetric groups of 128, 0.95 | Symmetric whole token, 1.0 | Asymmetric per head, full min–max range |
| Matrix product | INT4 operands with INT32 accumulation | Floating product of rounded values | CUTLASS INT4 product |

**Comparison.** The simulation command sets four widths but leaves several other experimental choices at library defaults. [The converter parser](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/checkpoint_utils/quantize_llama_checkpoint.py#L96-L125) fixes weight precision to four bits and uses the literal option spelling `--pretraiend_path_or_name`. The runtime grid and product evidence for the packed path appear in §§7–9.

## 2. Absorb RMSNorm gains and rotate the residual stream

**Main body.** [§3.4, Eq. (3), p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=4) uses the fact that a norm-preserving change of basis commutes with normalization once the learned channel gains are removed. [Stage 1a, Eq. (4), p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=5) changes a projection receiving $XQ$ to $Q^\top\operatorname{diag}(\alpha)W$ and rotates the output-side weights to emit the next residual in the same basis.

**Released code.** [The simulated fusion pass](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py#L45-L84) folds post-attention gains into up/gate, input gains into Q/K/V and the final norm into the language-model head. [Replacement RMSN](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/model_utils.py#L163-L182) computes variance in float32 on half inputs and returns the normalized tensor without a gain.

[fake_quant/rotation_utils.py, L15–L20](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py#L15-L20) · commit `5008669b08c1f11f9b64d52d16fddd47ca754c5a`

```python
    for linear in linear_layers:
        linear_dtype = linear.weight.dtype

        # Calculating new weight and bias
        W_ = linear.weight.data.double()
        linear.weight.data = (W_ * layernorm.weight.double()).to(linear_dtype)
```

[One randomized Hadamard](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/hadamard_utils.py#L85-L90) is shared by [embeddings, head and all layers](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py#L230-L250). [The input transformations](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py#L117-L131) right-multiply PyTorch weights by $Q$. [Output projections](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py#L133-L173) left-multiply by $Q^\top$.

**Comparison.** PyTorch stores the paper's matrices transposed. Multiplying the stored input columns by $\alpha$ and then right-multiplying by $Q$ gives precisely Eq. (4) after transposition. Both [simulation](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py#L52-L54) and [conversion](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/checkpoint_utils/rotation_utils.py#L25-L41) also subtract each embedding row's mean. Centering is a separate modification. Orthogonality alone does not establish exact invariance for it.

## 3. Insert the full feed-forward transform after gating

**Main body.** [Stage 1b and Figure 3, p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=5) put a full-width Hadamard after the nonlinear gate and product. The modified down projection absorbs its inverse, giving $HW_{\rm down}Q$ in row-vector notation.

**Released code.** [The simulated weight rewrite](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py#L162-L176) first applies the residual rotation and then [the input-side Hadamard](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/hadamard_utils.py#L108-L127). [The matching wrapper](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/quant_utils.py#L216-L225) transforms the activation before quantization. In the packed model the order appears directly in the module definition.

[e2e/quantized_llama/modeling_llama.py, L108–L114](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/quantized_llama/modeling_llama.py#L108-L114) · commit `5008669b08c1f11f9b64d52d16fddd47ca754c5a`

```python
        self.quantizer = quarot.nn.Quantizer()
        self.up_proj = quarot.nn.Linear4bit.from_float(self.up_proj)
        self.gate_proj = quarot.nn.Linear4bit.from_float(self.gate_proj)
        self.down_proj = torch.nn.Sequential(
            quarot.nn.OnlineHadamard(self.intermediate_size),
            quarot.nn.Quantizer(),
            quarot.nn.Linear4bit.from_float(self.down_proj)
```

**Comparison.** The gated product must be taken before mixing features. The transformed weight and input then cancel the extra orthogonal operation in exact arithmetic. [The composite-width implementation](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/functional/hadamard.py#L92-L101) combines a fast power-of-two transform with a small fixed factor as in [§3.1, Eq. (1), p. 3](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=3). [The packed wrapper](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/nn/hadamard.py#L5-L23) leaves forced FP32 disabled by default.

## 4. Split the attention transform into within-head and across-head factors

**Main body.** [Stage 1c, Eqs. (5)–(9), pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=6) moves a shared transform through the weighted sum of values in each head. The remaining factor mixes heads at a fixed feature position before the output projection.

**Released code.** The simulated and [packed rotation passes](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/checkpoint_utils/rotation_utils.py#L96-L101) transform V on its output axis in head-width blocks, while the output projection gets a full input-width transform.

[fake_quant/rotation_utils.py, L225–L226](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py#L225-L226) · commit `5008669b08c1f11f9b64d52d16fddd47ca754c5a`

```python
    apply_exact_had_to_linear(v_proj, had_dim=head_dim, output=True)
    apply_exact_had_to_linear(o_proj, had_dim=-1, output=False)
```

[The simulated partial transform](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/quant_utils.py#L227-L242) views the final width as heads by features. [The packed attention module](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/quantized_llama/modeling_llama.py#L91-L103) constructs an online transform of width `num_heads`.

[e2e/quantized_llama/modeling_llama.py, L82–L84](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/quantized_llama/modeling_llama.py#L82-L84) · commit `5008669b08c1f11f9b64d52d16fddd47ca754c5a`

```python
        attn_output = self.o_proj_hadamard(attn_output.transpose(-1, -2)).transpose(-1, -2)
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size).contiguous()
        attn_output = self.o_proj(attn_output)
```

**Comparison.** Moving the head axis last before transformation implements $H_{n_h}\otimes I_{d_h}$. The V projection has already supplied $I_{n_h}\otimes H_{d_h}$. Their product gives the full transform paired with the output weight. The across-head factor cannot generally move through the separate attention probabilities of different heads.

## 5. Quantize transformed weights with the simulated GPTQ recipe

**Main body.** [Stage 2a, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=6) applies a weight solver after the graph changes. [§5 setup, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=7) specifies 128 WikiText-2 training samples of 2,048 tokens and linear search over squared weight error.

**Released code.** [The Llama loader](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/model_utils.py#L40-L49) fixes sequence length at 2,048. [Training windows](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/data_utils.py#L13-L28) start at random token indices. [The driver](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/main.py#L50-L75) calls GPTQ before configuring low-bit inputs, V or keys. [The four subsets](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/gptq_utils.py#L188-L217) are K/V/Q, attention output, up/gate and down.

[fake_quant/gptq_utils.py, L218–L228](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/gptq_utils.py#L218-L228) · commit `5008669b08c1f11f9b64d52d16fddd47ca754c5a`

```python
            def add_batch(name):
                def tmp(_, inp, out):
                    gptq[name].add_batch(inp[0].data, out.data)
                return tmp
            handles = []
            for name in subset:
                handles.append(subset[name].register_forward_hook(add_batch(name)))
            for j in range(args.nsamples):
                outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
            for h in handles:
                h.remove()
```

[Input statistics](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/gptq_utils.py#L26-L38) use the flattened input of the wrapped linear itself, including any online Hadamard. [A new forward per subset](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/gptq_utils.py#L230-L246) lets later layers see prior weight rounding. [The per-channel grid](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/quant_utils.py#L269-L305) starts at the row absolute maximum divided by seven. [The search](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/quant_utils.py#L313-L338) considers 80 shrink factors from 1.00 through 0.21 in steps of 0.01.

[fake_quant/quant_utils.py, L330–L338](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/quant_utils.py#L330-L338) · commit `5008669b08c1f11f9b64d52d16fddd47ca754c5a`

```python
                q -= x
                q.abs_()
                q.pow_(self.norm)
                err = torch.sum(q, 1)
                tmp = err < best
                if torch.any(tmp):
                    best[tmp] = err[tmp]
                    self.scale[tmp] = scale1[tmp]
                    self.zero[tmp] = zero1[tmp]
```

**Comparison.** The field named `mse` turns on search. The default exponent `norm=2.4` scores $\sum_i |w_i-\widehat w_i|^{2.4}$, which can rank clipping thresholds differently from the paper's squared error. [The signed grid](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/quant_utils.py#L30-L38) clamps rounded four-bit codes to $[-8,7]$.

[The solver](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/gptq_utils.py#L48-L80) zeros dead columns, damps the Gram matrix by 1% of its mean diagonal and takes the upper Cholesky factor of its inverse. The example leaves activation ordering off.

[fake_quant/gptq_utils.py, L106–L117](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/gptq_utils.py#L106-L117) · commit `5008669b08c1f11f9b64d52d16fddd47ca754c5a`

```python
                q = self.quantizer.quantize(w.unsqueeze(1)).flatten()
                Q1[:, i] = q
                Losses1[:, i] = (w - q) ** 2 / d ** 2

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1

            Q[:, i1:i2] = Q1
            Losses[:, i1:i2] = Losses1 / 2

            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
```

Each rounded column contributes its scaled residual to subsequent columns. The 128-column computational block is independent of the KV group size. [The final write](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/gptq_utils.py#L121-L125) returns the reconstructed weights to their original tensor dtype. [Optional saving and loading](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/main.py#L50-L75) use a state dictionary on the transformed graph before activation quantizers are configured.


## 6. Distinguish checkpoint conversion from simulated evaluation

**Main body.** [Stage 2a, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=6) also permits round-to-nearest weight quantization. [Figure 3, p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=5) requires the deployed projection matrices to be stored in INT4.

**Released code.** [The converter](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/checkpoint_utils/quantize_llama_checkpoint.py#L11-L26) calls its own fusion, rotation and weight solver on a pretrained Llama. Its GPTQ module list includes an extra character.

[e2e/checkpoint_utils/gptq_utils.py, L297–L302](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/checkpoint_utils/gptq_utils.py#L297-L302) · commit `5008669b08c1f11f9b64d52d16fddd47ca754c5a`

```python
    quantizers = {}
    sequential = [
                ['self_attn.k_proj', 'self_attn.v_proj=', 'self_attn.q_proj'],
                ['self_attn.o_proj'],
                ['mlp.up_proj', 'mlp.gate_proj'],
                ['mlp.down_proj']
```

[e2e/checkpoint_utils/gptq_utils.py, L306–L309](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/checkpoint_utils/gptq_utils.py#L306-L309) · commit `5008669b08c1f11f9b64d52d16fddd47ca754c5a`

```python
        layer = layers[i].to(dev)
        full = dict(layer.named_modules())
        for names in sequential:
            subset = {n: full[n] for n in names}
```

**Source-level blocker.** A standard Llama has `self_attn.v_proj`. Looking up `self_attn.v_proj=` in the module dictionary is expected to raise a key error before the first subset is quantized. [The simulation list](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/gptq_utils.py#L189-L194) correctly targets the wrapped V module. The packed GPTQ path also lacks the simulation's pre-calibration wrapper setup. [The converter's fusion function](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/checkpoint_utils/rotation_utils.py#L25-L41) folds the gains but leaves the original norm modules in the calibration model. These code paths cannot be assumed to collect the same GPTQ inputs.

**Separate RTN branch.** [The converter's `--w_rtn` branch](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/checkpoint_utils/gptq_utils.py#L364-L402) iterates over linear modules, fits per-row scales and rounds directly with no Hessian. It requires ungrouped weights. [Key mapping](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/checkpoint_utils/quantize_llama_checkpoint.py#L29-L47) places the down and attention-output weights after their inserted transforms and quantizers.

[e2e/checkpoint_utils/quantize_llama_checkpoint.py, L48–L54](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/checkpoint_utils/quantize_llama_checkpoint.py#L48-L54) · commit `5008669b08c1f11f9b64d52d16fddd47ca754c5a`

```python
    for key, value in quantizers.items():
        new_key = _get_new_key(key)
        weight_scales = value.scale
        new_dict[f"{new_key}.weight_scales"] = weight_scales
        weight_matrix = new_dict[f"{new_key}.weight"]
        int_rounded_weight = (weight_matrix/weight_scales).round()
        new_dict[f"{new_key}.weight"] = pack_i4(int_rounded_weight.to(torch.int8))
```

[The signed packer](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/functional/quantization.py#L42-L49) converts codes to four-bit two's complement and stores alternating columns in low and high nibbles. [The writer](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/checkpoint_utils/quantize_llama_checkpoint.py#L56-L81) loads the remapped tensors into the custom model, checks missing and unexpected keys, saves it and writes the model mapping and Python definition.

**Comparison.** The serialized projection has a signed code matrix and one scale per output, with no separate weight zero point in this format. [The custom decoder](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/quantized_llama/modeling_llama.py#L173-L183) installs gain-free norms inside every block. For the final norm there is a further consistency concern. [The converter](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/checkpoint_utils/rotation_utils.py#L37-L41) folds `model.model.norm` into the head. Its [key filter](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/checkpoint_utils/quantize_llama_checkpoint.py#L34-L47) retains the final `model.norm.weight`, while the custom class assigns `self.norm` at the outer level. The trace cannot establish removal of the original inner final gain. The timing harness [constructs a model under disabled initialization](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/benchmark.py#L58-L68) and supplies no evidence of a successful converted-checkpoint reload.

## 7. Quantize activation rows and rescale the integer product

**Main body.** [Stage 2b, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=7) computes a symmetric scale for each token, rounds the input, accumulates in INT32 and rescales in FP16 using both token and output-channel scales.

**Released code.** [Simulated quantization](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/quant_utils.py#L158-L178) guards all-zero symmetric rows by assigning scale one. [The wrapper](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/quant_utils.py#L244-L256) quantizes and dequantizes before the floating projection and optionally does the same to its output. The packed input path returns integer storage and metadata.

[quarot/nn/quantization.py, L4–L13](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/nn/quantization.py#L4-L13) · commit `5008669b08c1f11f9b64d52d16fddd47ca754c5a`

```python
class Quantizer(torch.nn.Module):
    def __init__(self, input_clip_ratio=1.0):
        super().__init__()
        self.input_clip_ratio = input_clip_ratio
    
    def forward(self, x):
        scales_x = (torch.max(torch.abs(x), dim=-1)[0].unsqueeze(1)/7).to(torch.float16) * self.input_clip_ratio
        quantized_x = quarot.sym_quant(x, scales_x)
        packed_tensor = quarot.PackedQuantizedTensor(quantized_x, scales_x)
        return packed_tensor
```

[CUDA packing](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/kernels/quant.cu#L29-L43) divides by the token scale, rounds to nearest and clamps. [Linear4bit](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/nn/linear.py#L42-L56) passes the packed operands to [the extension](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/__init__.py#L37-L52). [CUTLASS configuration](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/kernels/gemm.cu#L16-L26) selects signed INT4 for both matrices with INT32 output and accumulation.

[quarot/kernels/quant.cu, L79–L80](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/kernels/quant.cu#L79-L80) · commit `5008669b08c1f11f9b64d52d16fddd47ca754c5a`

```cuda
    half xElement = int_to_half(q[col + row * cols]);
    x[col + row * cols] = scale_row[row] * scale_col[col] * xElement;
```

**Comparison.** The kernel converts the integer sum to half before multiplying by the two scales. The packed input quantizer takes the full maximum unless given a different ratio. [Both attention](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/quantized_llama/modeling_llama.py#L91-L103) and [MLP constructors](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/quantized_llama/modeling_llama.py#L105-L119) instantiate it without a clipping argument. The 0.9 setting in §5 is absent here. The packed formula also lacks the simulation's explicit zero-row safeguard.

## 8. Rotate keys after RoPE and distinguish the two KV grids

**Main body.** [Stage 1d, Eqs. (10)–(14), p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=6) places a shared orthogonal transform on each query and key *after* positional encoding. The score is unchanged before rounding because $(qH)(kH)^\top=qk^\top$. [Stage 2c and §5 setup, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=7) retain floating queries and compress both cache streams.

**Simulation.** [The driver](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/main.py#L79-L124) configures V output rounding independently of the linear input quantizer, keeps the language-model head input at 16 bits and wraps the positional function in every attention layer.

[fake_quant/rotation_utils.py, L288–L299](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py#L288-L299) · commit `5008669b08c1f11f9b64d52d16fddd47ca754c5a`

```python
    def forward(self, *args, **kwargs):
        q, k = self.func(*args, **kwargs)
        dtype = q.dtype
        q = hadamard_transform(q.float(), scale=1/math.sqrt(q.shape[-1])).to(dtype)
        k = hadamard_transform(k.float(), scale=1/math.sqrt(k.shape[-1])).to(dtype)
        (bsz, num_heads, seq_len, head_dim) = k.shape
        

        if self.k_groupsize == -1: #token-wise quantization
            token_wise_k = k.transpose(1, 2).reshape(-1, self.config.hidden_size)
            self.k_quantizer.find_params(token_wise_k)
            k = self.k_quantizer(token_wise_k).reshape((bsz, seq_len, num_heads, head_dim)).transpose(1, 2).to(q)
```

[The alternative branch](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py#L300-L307) rounds K per head. The README command uses the whole-token branch and leaves the V output quantizer ungrouped. Query rotation remains floating. The simulated pair is consumed immediately by the attention forward.

**Packed model.** [The attention forward](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/quantized_llama/modeling_llama.py#L40-L63) computes Q/K/V and applies RoPE before calling the cache. [Cache update](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/transformers/kv_cache.py#L183-L201) preserves the incoming tensors, transforms K and packs both K and V. The head-wise value rotation is already in the V weight.

[quarot/transformers/kv_cache.py, L11–L22](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/transformers/kv_cache.py#L11-L22) · commit `5008669b08c1f11f9b64d52d16fddd47ca754c5a`

```python
def asym_quantize_and_pack_i4(x: torch.Tensor):
    minq, maxq = get_minq_maxq(bits=4, sym=False)
    xmax = torch.amax(x, dim=-1, keepdim=True)
    xmin = torch.amin(x, dim=-1, keepdim=True)
    scale = ((xmax - xmin).clamp(min=1e-5) / maxq)
    zero = -xmin
    q = torch.clamp(torch.round((x + zero) / scale), 0, maxq)

    # pack int4
    q = q.to(dtype=torch.uint8)
    q = q[..., 0::2] | (q[..., 1::2] << 4)
    return q, scale, zero
```

[The layout](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/transformers/kv_cache.py#L138-L160) stores two unsigned codes per byte and two half-precision parameters per head, token and stream. [Reconstruction](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/transformers/kv_cache.py#L24-L28) uses $s q-z$ where $z=-\min(x)$ is a real offset. This differs from a rounded integer zero point. The range is floored at $10^{-5}$ before division by 15. The paper's 0.95 shrinkage is absent.

## 9. Follow the cache read separately for prefill and decode

**Main body.** [Stage 2c, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=7) describes loading KV segments, dequantizing, and evaluating attention with online softmax. That description is most directly applicable during decode.

**Released code.** For the first call at each layer [the cache initializes its pages](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/transformers/kv_cache.py#L212-L240) and returns the original incoming tensors. A later call must contain a single new token.

[quarot/transformers/kv_cache.py, L238–L244](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/transformers/kv_cache.py#L238-L244) · commit `5008669b08c1f11f9b64d52d16fddd47ca754c5a`

```python
                layer_idx=layer_idx
            )
            return orig_key_states, orig_value_states
        else:
            assert added_length == 1
            append_kv = append_kv_f16 if self.disable_quant else append_kv_i4
            append_kv(
```

[The append branch](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/transformers/kv_cache.py#L243-L257) returns a callable. [Its query transform](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/transformers/kv_cache.py#L111-L127) applies the same normalized Hadamard on the new Q and selects INT4 cache decode.

[e2e/quantized_llama/modeling_llama.py, L70–L80](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/quantized_llama/modeling_llama.py#L70-L80) · commit `5008669b08c1f11f9b64d52d16fddd47ca754c5a`

```python
        if isinstance(cache_out, tuple):
            key_states, value_states = cache_out
            attn_output = self._flash_attention_forward(
                query_states, 
                key_states, 
                value_states, 
                query_length=q_len, 
                attention_mask=attention_mask
            )
        else:
            attn_output = cache_out(query_states)
```

**Comparison.** Prefill writes packed pages, yet FlashAttention consumes the pre-cache K and V returned as a tuple. Its query and key have RoPE but omit the extra paired Hadamard. Decode reads packed pages, including the newly appended token. The kernel [accepts half queries and returns half outputs](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/kernels/flashinfer.cu#L9-L45) with rotary mode disabled. [The paged loop](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/kernels/include/flashinfer/decode.cuh#L628-L647) loads scale and offset pairs and passes them to the dot product.

[quarot/kernels/include/flashinfer/decode.cuh, L109–L119](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/kernels/include/flashinfer/decode.cuh#L109-L119) · commit `5008669b08c1f11f9b64d52d16fddd47ca754c5a`

```cuda
    // do not apply rotary embedding
    k_vec.cast_load(
      quant::get_ptr(smem, tx * vec_size),
      scale, zero
    );
  }
  x = 0.f;
#pragma unroll
  for (size_t i = 0; i < vec_size; ++i) {
    x += q_vec[i] * k_vec[i] * sm_scale;
  }
```

[Value reconstruction and state merging](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/kernels/include/flashinfer/decode.cuh#L140-L155) use [a running maximum and exponential rescaling](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/kernels/include/flashinfer/state.cuh#L68-L93). Although the paper describes FP16 dot products, the displayed CUDA implementation declares float vectors and a float accumulator internally. The 4-bit KV representation describes memory storage. It does not imply INT4 attention-score arithmetic.

**Limits.** [The cache constructor](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/e2e/quantized_llama/modeling_llama.py#L132-L150) computes head width using the KV head count. [The binding](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/kernels/bindings.cpp#L138-L151) requires width 128. This is consistent with the 7B example using equal head counts. For grouped-query configurations, dividing hidden width by fewer KV heads can violate that requirement. The simulation's whole-token reshape likewise assumes that all key heads together span the hidden width. This static comparison does not certify runtime compatibility, exact invariance after centering, checkpoint round trips or benchmark results.
