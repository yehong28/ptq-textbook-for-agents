# Quartet | Which products use FP4 in forward and backward training?

**Roberto L. Castro, Andrei Panferov, Soroush Tabesh, Oliver Sieberling, Jiale Chen, Mahdi Nikdan, Saleh Ashkboos and Dan Alistarh.** *Quartet: Native FP4 Training Can Be Optimal for Large Language Models*, NeurIPS 2025. [Conference manuscript](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=1) · [Local PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf) · [Pinned source tree](https://github.com/IST-DASLab/Quartet/tree/00ccd38e544ac5fd56b7837844a427114b884ef8)

Quartet treats the precision of a linear layer's forward product and its two gradient products as separate choices. It studies how they affect the model size and training data needed for a target loss. The paper's selected method uses deterministic QuEST projection for the forward pass and round-to-nearest (RTN) after randomized rotations for the backward pass.

**Execution paths.** In `ptq/codebases/git-clones/IST-DASLab/Quartet/00ccd38e544ac5fd56b7837844a427114b884ef8`, [README.md, L28–L42](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/README.md#L28-L42) distinguishes a pseudo-quantized pretraining command from a native operator benchmark. The two must be traced separately. In particular, **the training script requests stochastic backward rounding**. The scaling fit is a third piece of code in a notebook. Notebook ranges below refer to the literal JSON source lines of the pinned files.

## 1. Construct the model and resolve the training recipe

**Main body.** [§3, p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=4) describes Llama-style pretraining on C4, with a shared power-of-two scale for each 32 consecutive MXFP4 values. [§4.4, pp. 7–8](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=7) and [Fig. 3, p. 8](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=8) specify quantization around the three matrix products of a linear layer.

**Released code.** The command uses six layers of width 640, five heads, peak learning rate 0.0012 and a three-billion-token target ([main_setup.sh, L7–L19](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/main_setup.sh#L7-L19)). It passes the quantizer names, JSON arguments and backward scheme to `src/main.py` ([main_setup.sh, L103–L127](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/main_setup.sh#L103-L127), [src/config/base.py, L192–L217](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/config/base.py#L192-L217)). The active forward quantizers use their defaults.

[main_setup.sh, L78–L84](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/main_setup.sh#L78-L84)

```bash
export W_QUANT="QuestMXFP4Quantizer"
export W_BITS=4
export W_QUANT_KWARGS="{}"

export A_QUANT="QuestMXFP4Quantizer"
export A_BITS=4
export A_QUANT_KWARGS="{}"
```

[main_setup.sh, L86–L88](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/main_setup.sh#L86-L88)

```bash
export G_QUANT="AlbertTsengQuantizer"
export G_BITS=4
export G_QUANT_KWARGS="{\"stochastic\": true, \"rerotate\":\"signs\"}"
```

The script exports vocabulary size 32,000 but passes no `--vocab-size` argument. The parser defaults to 50,304 and sequence length 512 ([src/config/base.py, L145–L148](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/config/base.py#L145-L148), [src/config/base.py, L168–L185](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/config/base.py#L168-L185)). On a fresh data build, the C4 helper uses a Llama-2 tokenizer and reserves 0.05% of the shuffled training split as validation ([src/data/utils.py, L43–L44](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/data/utils.py#L43-L44), [src/data/c4.py, L8–L29](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/data/c4.py#L8-L29)). Training and validation readers consume the prepared token streams ([src/main.py, L243–L262](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/main.py#L243-L262)).

The command divides the nominal token budget by $64\times8\times512$ and floors the result ([main_setup.sh, L96–L103](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/main_setup.sh#L96-L103)). Eight workers split the effective batch into 64 sequences per worker with one local microstep ([src/main.py, L21–L24](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/main.py#L21-L24), [src/distributed/ddp.py, L25–L39](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/distributed/ddp.py#L25-L39)). This yields 11,444 optimizer steps, 1,144 warmup steps and 2,999,975,936 training tokens by arithmetic.

The launcher builds a fresh Llama ([src/main.py, L56–L64](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/main.py#L56-L64), [src/models/utils.py, L13–L26](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/utils.py#L13-L26)). The attention input and output projections and the two MLP projections get the configured quantizers ([src/models/base.py, L32–L59](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/base.py#L32-L59), [src/models/llama.py, L78–L114](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/llama.py#L78-L114), [src/models/llama.py, L117–L132](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/llama.py#L117-L132), [src/models/llama.py, L157–L173](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/llama.py#L157-L173)). The score and value products inside attention run through ordinary attention operators ([src/models/llama.py, L137–L151](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/llama.py#L137-L151)). The embedding and final language-model head remain ordinary modules and are subtracted from the reported non-embedding count ([src/models/llama.py, L188–L197](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/llama.py#L188-L197), [src/main.py, L76–L84](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/main.py#L76-L84)).

## 2. Transform, scale and mask each forward operand

**Main body.** [§4.3, pp. 6–7](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=6) and [its summary on p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=7) favor low projection error in the forward pass. [Fig. 3, p. 8](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=8) shows a shared fixed orthogonal transform on the inner dimension before projecting both operands. In exact arithmetic $(XH)(WH)^\top=XW^\top$.

**Released code.** The class registry selects `QuestMXFP4Quantizer` and `AlbertTsengQuantizer` ([src/models/quantization/quantizers/__init__.py, L94–L99](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/quantizers/__init__.py#L94-L99)). Each `QuantizedLinear` sends the transformed, reconstructed activation and weight into the selected autograd function.

[src/models/quantization/__init__.py, L36–L42](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/__init__.py#L36-L42)

```python
    def forward(self, x): 
        xq = self.activation_quantizer(x)
        wq = self.weight_quantizer(self.weight)
        return self.backward_scheme(
            xq,
            wq,
        )
```

The forward quantizer builds a normalized $32\times32$ Hadamard from an identity matrix ([src/models/quantization/quantizers/mxfp4.py, L149–L161](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/quantizers/mxfp4.py#L149-L161)). It requests a clipping mask and deterministic rounding.

[src/models/quantization/quantizers/mxfp4.py, L130–L137](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/quantizers/mxfp4.py#L130-L137)

```python
        x_dequantized, mask = mxfp4_forward_kernel_wrapper(
            x,
            hadamard_matrix,
            return_clip_mask=True,
            stochastic_round=False,
            quest=True,
            gaussian_scale=2.92247856 / 6.0,
        )
```

The Triton wrapper makes the input contiguous and fixes the group size at 32 ([src/models/quantization/quantizers/mxfp4_triton.py, L187–L195](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/quantizers/mxfp4_triton.py#L187-L195), [src/models/quantization/quantizers/mxfp4_triton.py, L202–L220](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/quantizers/mxfp4_triton.py#L202-L220)). The kernel flattens to groups, right-multiplies by the Hadamard and computes a scale for each transformed group ([src/models/quantization/quantizers/mxfp4_triton.py, L33–L48](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/quantizers/mxfp4_triton.py#L33-L48)).

[src/models/quantization/quantizers/mxfp4_triton.py, L51–L57](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/quantizers/mxfp4_triton.py#L51-L57)

```python
    if quest:
        mean_squared = tl.sum(x_had_grouped * x_had_grouped, axis=-1, keep_dims=True) / group_size
        mean = tl.sum(x_had_grouped, axis=-1, keep_dims=True) / group_size
        std = tl.sqrt(mean_squared - mean * mean)
        scales = gaussian_scale * std + 1e-8
        shared_exps = tl.exp2(tl.floor(tl.log2(scales)))
        x_had_scaled = x_had_grouped / shared_exps
```

The scale uses **centered population standard deviation**, $\sqrt{E[u^2]-E[u]^2}$, multiplied by $2.92247856/6$. It adds $10^{-8}$ then rounds down to a power of two. The mean affects the scale only. The quantized signal itself retains its mean. This gives a precise interpretation of the paper's RMSE-based clipping description.

The deterministic branch rounds magnitudes to $0,0.5,1,1.5,2,3,4,6$. Strict greater-than tests choose the lower magnitude at a midpoint ([src/models/quantization/quantizers/mxfp4_triton.py, L130–L159](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/quantizers/mxfp4_triton.py#L130-L159)). The mask uses a different threshold from the last rounding midpoint of five.

[src/models/quantization/quantizers/mxfp4_triton.py, L160–L165](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/quantizers/mxfp4_triton.py#L160-L165)

```python
    if clip_mask_ptr is not None:
        tl.store(
            clip_mask_ptr + offsets,
            tl.reshape(x_had_scaled_abs < 6, (BLOCK_SIZE,)),
            mask=mask
        )
```

For example, normalized magnitudes 5.5 and 6 both reconstruct to six, but only 5.5 passes the gradient mask. The kernel multiplies the code by the shared scale and writes a floating tensor of the input dtype ([src/models/quantization/quantizers/mxfp4_triton.py, L168–L174](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/quantizers/mxfp4_triton.py#L168-L174), [src/models/quantization/quantizers/mxfp4_triton.py, L187–L194](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/quantizers/mxfp4_triton.py#L187-L194)). The selected scheme saves those two tensors, while the quantizers separately save the forward transform and mask ([src/models/quantization/quantizers/mxfp4.py, L138–L146](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/quantizers/mxfp4.py#L138-L146)).

[src/models/quantization/backward.py, L59–L62](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/backward.py#L59-L62)

```python
    def forward(ctx, x, w, g_quantizer):
        ctx.save_for_backward(x, w)
        ctx.g_quantizer = g_quantizer
        return F.linear(x, w, None)
```

This is simulated MXFP4 operand precision. The multiplication here consumes reconstructed tensors. The native path appears in section 5 below.

## 3. Requantize along each gradient product's reduction dimension

**Main body.** [§4.3 and footnote 2, p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=7) explain the final choice of RTN for backpropagation. The projection-magnitude correction $S$ discussed there is an alignment diagnostic. [§4.4, Fig. 3, p. 8](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=8) uses a range correction and one randomized transform shared between operands of each product.

**Released code.** [main_setup.sh, L92–L93](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/main_setup.sh#L92-L93) selects the last entry of [src/models/quantization/backward.py, L88–L100](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/backward.py#L88-L100). Write $E$ for the output gradient, and $X_q,W_q$ for the forward reconstructions. The backward function randomizes once, then uses the same quantizer for all four operands. With the selected `signs` mode, the stored matrix is right-multiplied by a diagonal of random signs ([src/models/quantization/quantizers/mxfp4.py, L37–L60](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/quantizers/mxfp4.py#L37-L60)). In this row-vector implementation that flips **output** coordinates of the transform. A sign flip after mixing preserves each magnitude and therefore the max-based grid. It need not produce the same mixing as flipping input signs before a Hadamard.

[src/models/quantization/backward.py, L69–L75](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/backward.py#L69-L75)

```python
        ctx.g_quantizer.re_randomize()
        
        grad_x = F.linear(
            ctx.g_quantizer(e),
            ctx.g_quantizer(w.T.contiguous()),
            None,
        ) # Q(E)Q(W)
```

Since `F.linear(a,b)` computes $ab^\top$, the activation derivative approximates $EW_q$. The weight derivative needs a different reduction. The code flattens batch and sequence, transposes each matrix, then groups along the resulting token axis.

[src/models/quantization/backward.py, L78–L83](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/backward.py#L78-L83)

```python
        batch_seq_dim = math.prod(x.shape[:-1])
        grad_w = torch.einsum(
            "ib,jb->ij",
            ctx.g_quantizer(e.reshape(batch_seq_dim, -1).T.contiguous()),
            ctx.g_quantizer(x.reshape(batch_seq_dim, -1).T.contiguous()),
        ) # Q(Et)Q(Xt)t
```

The gradient quantizer forwards the stochastic flag and selects the non-QuEST branch ([src/models/quantization/quantizers/mxfp4.py, L15–L28](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/quantizers/mxfp4.py#L15-L28), [src/models/quantization/quantizers/mxfp4.py, L45–L50](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/quantizers/mxfp4.py#L45-L50)). Its scale depends on the group maximum.

[src/models/quantization/quantizers/mxfp4_triton.py, L59–L61](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/quantizers/mxfp4_triton.py#L59-L61)

```python
        scales = tl.max(tl.abs(x_had_grouped), axis=-1, keep_dims=True)
        shared_exps = tl.exp2(tl.floor(tl.log2(scales)) - 2) / (3/4)
        x_had_scaled = x_had_grouped / shared_exps
```

If $p=2^{\lfloor\log_2 \max |u|\rfloor-2}$, division by $p/(3/4)$ places the normalized amplitudes on the grid after a $3/4$ factor. Reconstruction by that same scale contributes $4/3$ per operand. Across two operands this accounts for $16/9$ in the product. The branch has no explicit floor for an all-zero group, so zero-scale behavior needs separate testing.

**Appendix detail.** [Appendix A.1, Algorithm 1, backward steps 3–10, p. 16](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=16) writes those $3/4$ input and $16/9$ output factors explicitly. The scaling algebra agrees with the simulated path. The active rounding rule differs.

[src/models/quantization/quantizers/mxfp4_triton.py, L123–L129](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/quantizers/mxfp4_triton.py#L123-L129)

```python
        prob_up = (x_had_scaled_abs - x_fp4_low) / (x_fp4_high - x_fp4_low)
        sampled_prob = tl.rand(seed, offsets).reshape(BLOCK_SIZE // hadamard_dim, hadamard_dim)
        x_fp4 = tl.where(
            sampled_prob < prob_up,
            x_fp4_high,
            x_fp4_low,
        ) * x_had_scaled_sign
```

The two adjacent magnitudes come from [src/models/quantization/quantizers/mxfp4_triton.py, L70–L121](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/quantizers/mxfp4_triton.py#L70-L121). Each invocation receives a random seed ([src/models/quantization/quantizers/mxfp4_triton.py, L196–L199](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/quantizers/mxfp4_triton.py#L196-L199)). The same stochastic setting also appears in [sweep_tokens_backward.sh, L50–L53](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/sweep_tokens_backward.sh#L50-L53). Deterministic backward RTN is available through the other branch at [src/models/quantization/quantizers/mxfp4_triton.py, L130–L159](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/quantizers/mxfp4_triton.py#L130-L159) when `stochastic` is false. The script's choice matters for both gradient products, even though the forward QuEST pass is deterministic.

## 4. Propagate the masks and update the trainable parameters

**Main body.** [Fig. 3, p. 8](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=8) applies the two forward clipping masks before undoing the fixed Hadamard. [§3, p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=4) specifies AdamW, gradient clipping and a cosine schedule.

**Released code.** Once the custom backward returns its two matrix products ([src/models/quantization/backward.py, L85–L85](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/backward.py#L85-L85)), each forward quantizer applies its own mask in the transformed basis and then the transpose of the forward transform.

[src/models/quantization/quantizers/mxfp4.py, L143–L146](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/quantization/quantizers/mxfp4.py#L143-L146)

```python
    def backward(ctx, grad_output):
        hadamard_matrix, mask = ctx.saved_tensors
        grad_input = (grad_output * mask.to(grad_output.dtype)).view(-1, hadamard_matrix.shape[0]) @ hadamard_matrix.T
        return grad_input.view(ctx.x_shape), None, None
```

The model computes token cross-entropy ([src/models/llama.py, L235–L249](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/llama.py#L235-L249)). The optimizer loop runs under bfloat16 autocast, divides by the accumulation count, backpropagates, clips gradients to norm 1, steps AdamW and advances the scheduler ([src/optim/base.py, L37–L50](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/optim/base.py#L37-L50), [src/optim/base.py, L188–L209](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/optim/base.py#L188-L209)). Weight decay defaults to 0.1 and the cosine OneCycle schedule takes its initial phase from the warmup fraction ([src/config/base.py, L50–L59](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/config/base.py#L50-L59), [src/config/base.py, L70–L77](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/config/base.py#L70-L77), [src/main.py, L94–L100](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/main.py#L94-L100), [src/main.py, L116–L130](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/main.py#L116-L130)).

**Inference and persistence.** The forward quantizers have no evaluation bypass. Without targets the language-model head evaluates only the last position ([src/models/llama.py, L250–L257](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/models/llama.py#L250-L257)). Both checkpoint intervals default to zero ([src/config/base.py, L28–L29](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/config/base.py#L28-L29), [src/optim/base.py, L123–L137](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/optim/base.py#L123-L137)). The optional resume path saves and restores model, optimizer and scheduler states ([src/optim/utils.py, L245–L266](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/src/optim/utils.py#L245-L266)). This training command supplies no packed FP4 model export.

## 5. Locate the native MXFP4 operators

**Main body.** [§4.4, pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=8) and [the two kernel stages on p. 9](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=9) separate fused Hadamard, scale, code and mask generation from block-scaled matrix multiplication.

**Released code.** The README directs the benchmark to [QuTLASS revision 66e0d48](https://github.com/IST-DASLab/qutlass/tree/66e0d48acb35dba35d6653e86955566a458b7d3d) ([README.md, L38–L42](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/README.md#L38-L42)). The notebook's `CudaGemm` calls `fusedQuantizeMx_op` twice, saves both codes, scales and masks, and reorders each scale array before the native product ([notebooks/benchmark_mxfp4.ipynb, L895–L919](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/benchmark_mxfp4.ipynb#L895-L919), [notebooks/benchmark_mxfp4.ipynb, L1001–L1025](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/benchmark_mxfp4.ipynb#L1001-L1025)). The custom operator passes packed bytes and E8M0 views to the imported library.

[notebooks/benchmark_mxfp4.ipynb, L886–L888](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/benchmark_mxfp4.ipynb#L886-L888)

```json
    "    return matmul_mxf4_bf16_tn(\n",
    "        x.view(torch.uint8), w.view(torch.uint8), xs.view(torch.float8_e8m0fnu), ws.view(torch.float8_e8m0fnu), alpha\n",
    "    )\n",
```

Backward uses dedicated transpose and requantization operations, two matrix products, unpacked masks and inverse forward transforms ([notebooks/benchmark_mxfp4.ipynb, L922–L955](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/benchmark_mxfp4.ipynb#L922-L955), [notebooks/benchmark_mxfp4.ipynb, L975–L979](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/benchmark_mxfp4.ipynb#L975-L979), [notebooks/benchmark_mxfp4.ipynb, L1038–L1080](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/benchmark_mxfp4.ipynb#L1038-L1080)). Its test sets the deterministic flag, which skips the conditional sign refresh ([notebooks/benchmark_mxfp4.ipynb, L565–L565](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/benchmark_mxfp4.ipynb#L565-L565), [notebooks/benchmark_mxfp4.ipynb, L1032–L1036](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/benchmark_mxfp4.ipynb#L1032-L1036), [notebooks/benchmark_mxfp4.ipynb, L1141–L1141](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/benchmark_mxfp4.ipynb#L1141-L1141)). The native wrapper's backward multiplier is `1./9.` ([notebooks/benchmark_mxfp4.ipynb, L988–L989](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/benchmark_mxfp4.ipynb#L988-L989), [notebooks/benchmark_mxfp4.ipynb, L1047–L1053](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/benchmark_mxfp4.ipynb#L1047-L1053), [notebooks/benchmark_mxfp4.ipynb, L1065–L1071](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/benchmark_mxfp4.ipynb#L1065-L1071)). Reconciling that scalar with Algorithm 1 requires the scaling convention inside the external operators. The notebook alone does not establish the equivalence.

## 6. Translate validation losses into a precision choice

**Main body.** [§4.1, Eq. 1, p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=4) and [its interpretation on p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=5) replace model size $N$ by $N\,\mathrm{eff}_N$ and data volume $D$ by $D\,\mathrm{eff}_D$. [§5, p. 9](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=9) describes a baseline fit followed by separate efficiency fits.

**Released code.** The plotting notebook embeds a loss table, converts size labels to non-embedding counts and uses $512\times512$ tokens per step ([notebooks/plots.ipynb, L28–L40](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/plots.ipynb#L28-L40), [notebooks/plots.ipynb, L339–L345](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/plots.ipynb#L339-L345), [notebooks/plots.ipynb, L593–L603](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/plots.ipynb#L593-L603)). It exponentiates three fitted parameters to obtain positive $A,B,E$, then minimizes Huber loss on log-loss residuals with multiple initial points ([notebooks/plots.ipynb, L578–L590](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/plots.ipynb#L578-L590), [notebooks/plots.ipynb, L607–L621](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/plots.ipynb#L607-L621), [notebooks/plots.ipynb, L623–L656](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/plots.ipynb#L623-L656)). The backward-only and forward-only fits keep the base parameters fixed, each fitting one efficiency without explicit bounds ([notebooks/plots.ipynb, L707–L728](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/plots.ipynb#L707-L728), [notebooks/plots.ipynb, L732–L769](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/plots.ipynb#L732-L769), [notebooks/plots.ipynb, L808–L839](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/plots.ipynb#L808-L839), [notebooks/plots.ipynb, L843–L878](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/plots.ipynb#L843-L878)). Their joint prediction is Eq. 1.

[notebooks/plots.ipynb, L827–L827](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/plots.ipynb#L827-L827)

```json
    "    return (np.exp(a) / (N * effn) ** alpha + np.exp(b) / (D * effd) ** beta) ** gamma + np.exp(e)\n",
```

**Baseline ambiguity.** The paper names FP8 forward and backward as its baseline. The fit selects rows keyed `BF16` in both directions ([notebooks/plots.ipynb, L599–L603](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/plots.ipynb#L599-L603)). The plotting code labels those same rows `FP8:FP8` ([notebooks/plots.ipynb, L1236–L1242](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/plots.ipynb#L1236-L1242)). The notebook establishes the mapping of labels, but cannot identify the physical training precision of those historical runs.

[§4.2, pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=5) and [the budget formula on p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/3e11872d3bc9bfba34e1752fef87639c-Paper-Conference.pdf#page=6) compare the predicted losses holding inference and training budgets fixed. For forward speedup $f$ and backward speedup $b$, the training speedup is $t=(1/(3f)+2/(3b))^{-1}$. The notebook evaluates the fully quantized case at $(Nf,Dt/f)$.

[notebooks/plots.ipynb, L1122–L1127](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/plots.ipynb#L1122-L1127)

```json
    "    full_fp4_losses = unified_model(\n",
    "        ns_grid * forward_speedups,\n",
    "        dns_grid * ns_grid * (forward_speedups**-1 * 1/3 + backward_speedups**-1 * 2/3)**-1 / forward_speedups,\n",
    "        True,\n",
    "        True,\n",
    "    )\n",
```

It evaluates the three remaining precision pairs by setting one or both speedups to one and takes the minimum predicted loss at each grid point ([notebooks/plots.ipynb, L893–L901](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/plots.ipynb#L893-L901), [notebooks/plots.ipynb, L1102–L1134](https://github.com/IST-DASLab/Quartet/blob/00ccd38e544ac5fd56b7837844a427114b884ef8/notebooks/plots.ipynb#L1102-L1134)). The choice depends on the assumed speeds and the fitted efficiencies.

**Verification boundary.** This comparison follows the local trainer and notebook source cells. The external QuTLASS implementation, run provenance behind the loss table, numerical fits, native kernels and model training remain unverified.
