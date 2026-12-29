# AnyBCQ | One set of sign planes and a different fit for each precision

**Gunho Park, Jeongin Bae, Beomseok Kwon, Byeongwook Kim, Se Jung Kwon and Dongsoo Lee.** *AnyBCQ: Hardware Efficient Flexible Binary-Coded Quantization for Multi-Precision LLMs*, ICLR 2026. [Paper](https://openreview.net/pdf?id=XPIEkFdEDi) · [Local manuscript text](https://openreview.net/pdf?id=XPIEkFdEDi)

**Execution path.** [naver-aics/anybcq at `c316a4d06fc7714aa6b500b4d607a08ec6fe0b24`](https://github.com/naver-aics/anybcq/tree/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24) is checked out at `ptq/codebases/git-clones/naver-aics/anybcq/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24`. The [Llama-3.1-8B PTQ example](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/README.md#L54-L85) runs `run_clm.py`. It builds a two-bit representation, adds a third plane and then a fourth. At three bits inference reads the first three planes with the **three-bit** coefficients. Merely truncating the four-bit coefficient vector would generally give different weights.

## 1. Establish the objective and the actual recipe

**Main body.** [§2.2, p. 4](https://openreview.net/pdf?id=XPIEkFdEDi#page=4) represents a weight group as a sum of signed binary bases multiplied by real coefficients. [§3.2 and Algorithm 1, pp. 5–6](https://openreview.net/pdf?id=XPIEkFdEDi#page=5) first minimize weight reconstruction error to initialize a precision, then reduce decoder-block output error with its binary assignments fixed. Higher precisions preserve all previously allocated sign planes. Their coefficients can be refitted independently.

[README.md, L72–L80](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/README.md#L72-L80) · commit `c316a4d06fc7714aa6b500b4d607a08ec6fe0b24`

```bash
  --w_lr1 1e-4 --w_lr2 1e-4 --w_lr3 1e-4 \
  --n_bits_w 2 \
  --add_bits 2 \
  --group_size 128 \
  --num_samples 512 \
  --iters_w 5000 \
  --input_prob 0.5 \
  --asymmetric False \
  --train_beta False \
```

**Comparison with [§4.1, p. 7](https://openreview.net/pdf?id=XPIEkFdEDi#page=7).** The recipe agrees on 512 C4 samples, group size 128 and initial learning rate 0.0001. The paper's standard setting uses asymmetric BCQ and ten epochs. [Argument defaults](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/arguments.py#L111-L125) enable asymmetry and trainable offsets, but this command turns both off. It specifies 5,000 optimizer steps per block and precision. [The driver](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/run_clm.py#L356-L384) sets activation width to 16 and forwards weight and optimization arguments. [The head option defaults off](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/arguments.py#L148-L159), and [decoder replacement](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/utils/swap_linear.py#L93-L115) skips names containing `lm_head` or `project`.

[The C4 branch](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/data_utils.py#L33-L52) requests the first English shard and, when validation is absent, selects the first percent of the respective splits. [Tokenized text is concatenated and chunked](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/run_clm.py#L246-L277) with a default cap of 1,024 tokens. [The training split is selected and truncated to its first requested entries](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/run_clm.py#L334-L353). With [batch size two](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/README.md#L65-L71) and a full 512 examples this gives 256 cached batches. The [cache length](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/cached_loader.py#L147-L164) and [optimizer loop](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/anybcq.py#L243-L261) imply 19 full traversals plus 136 steps, rather than ten traversals.

## 2. Preserve a full-precision target while advancing two compressed histories

**Main body.** [§3.2, p. 6](https://openreview.net/pdf?id=XPIEkFdEDi#page=6) compares full and quantized decoder outputs. The implementation must preserve the full-precision reference while replacing blocks in order.

[The first module-list entry](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/anybcq.py#L76-L102) is temporarily wrapped. [The wrapper](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/cached_loader.py#L175-L190) captures both the input and computed output, stores other arguments and interrupts the forward pass. [The initial cache](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/cached_loader.py#L53-L72) starts two compressed histories from those same original inputs. For later blocks [the previous full-precision output becomes the next teacher input](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/cached_loader.py#L92-L110).

[anybcq/quantization/anybcq.py, L119–L128](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/anybcq.py#L119-L128) · commit `c316a4d06fc7714aa6b500b4d607a08ec6fe0b24`

```python
            for i in range(self.add_bits + 1):
                if i == 0:
                    cached_data.set_precision(self.wq_params["n_bits"])
                else:
                    cached_data.set_precision(self.wq_params["n_bits"] + self.add_bits)
                cached_dataloader = DataLoader(
                    cached_data,
                    shuffle=True,
                    batch_size=1,
                )
```

For the two-bit fit, the input cache contains two-bit upstream activations. Both the three- and four-bit fits select the **maximum** precision cache. Only [the endpoint fits refresh the two compressed histories](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/anybcq.py#L141-L153), by [replaying the current block over the selected inputs](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/cached_loader.py#L123-L138). Consequently an interior precision is trained against errors from the maximum-width upstream network. This is a release-specific approximation to calibrating each complete precision path separately.

## 3. Initialize the two-bit planes by greedy residuals, then reassign codes

**Main body.** [§2.2, p. 4](https://openreview.net/pdf?id=XPIEkFdEDi#page=4) and [Algorithm 1, lines 3–8, p. 5](https://openreview.net/pdf?id=XPIEkFdEDi#page=5) alternate a scale solve and a binary assignment search after greedy initialization. [The block converter](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/anybcq.py#L108-L116) passes 20 rounds and `packing=False`. [The imported quantizer](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/utils/swap_linear.py#L10-L29) lives in `bcq_asym.py` even for symmetric runs.

[Grouping](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/bcq_asym.py#L33-L45) turns consecutive entries of each output row into 128-element groups. The [default weights on reconstruction errors](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/bcq_asym.py#L9-L20) are uniform. [The symmetric branch](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/bcq_asym.py#L73-L90) returns a zero offset β for every group.

[anybcq/quantization/bcq_asym.py, L192–L198](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/bcq_asym.py#L192-L198) · commit `c316a4d06fc7714aa6b500b4d607a08ec6fe0b24`

```python
    r, w_hat = w.clone(), 0.0
    for i in range(n_bits):
        b = r.sign()
        if wf is not None:
            denom = torch.sum(wf, dim=1)
            alpha = (r.abs() * wf).sum(dim=1) / torch.clamp(denom, min=1e-12)
            alpha[torch.isnan(alpha)] = 0.0
```

[The residual update](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/bcq_asym.py#L199-L205) subtracts the signed component and stores its sign and coefficient. With no weighting, the mean absolute residual equals the paper's inner product with the sign vector divided by group length for nonzero residuals.

[anybcq/quantization/bcq_asym.py, L216–L223](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/bcq_asym.py#L216-L223) · commit `c316a4d06fc7714aa6b500b4d607a08ec6fe0b24`

```python
        Bt = B.transpose(1, 2)
        if wf is not None:
            Bt = Bt * wf.unsqueeze(1)
        B_cov = Bt.bmm(B)
        Btw = Bt.bmm(w.unsqueeze(-1)).view(d1, n_bits)

        Alpha_new = batch_cg_torch(B_cov, Btw, x=Alpha)
        Alpha_new, _ = Alpha_new.abs().sort(descending=True)
```

The groupwise normal equations are solved using [batched conjugate gradients](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/bcq_asym.py#L278-L294) with the previous coefficient vector as the starting point, as many iterations as unknowns and small additions to denominators. Taking absolute values and sorting is followed by [fresh sign assignments](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/bcq_asym.py#L232-L236), so a reordered basis is allowed at this stage. [The binary search](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/bcq_asym.py#L248-L275) enumerates possible signed sums, sorts them and compares each weight with midpoints. The strict less-than comparison selects the upper interval at a midpoint.

**Asymmetric option.** For the paper's default mode, [initial β is a weighted group mean](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/bcq_asym.py#L102-L119). [The augmented system](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/bcq_asym.py#L150-L180) solves jointly for scales and an intercept, and the reassignment search compares against the centered weights. This β belongs to the weight group. It is separate from the linear layer's output bias.

## 4. Minimize block output error with fixed signs

[The temporary module](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/utils/swap_linear.py#L40-L53) retains the original weight for subsequent expansion. [`BCQLinear`](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/bcq_linear.py#L147-L165) holds the signs as a buffer and exposes the current scales as individual parameters. The active unpacked forward constructs the weight from these signs.

[anybcq/quantization/bcq_linear.py, L195–L202](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/bcq_linear.py#L195-L202) · commit `c316a4d06fc7714aa6b500b4d607a08ec6fe0b24`

```python
            weight = torch.einsum(
                "oib,oiab->oia",
                grad_fn(alpha, self.num_alpha),
                self.fpBinary.to(alpha.dtype),
            )
            weight = weight + self.beta.unsqueeze(-1)
            weight = weight.reshape([weight.shape[0], -1])
            weight = weight.to(input.dtype)
```

The contraction sums over planes, then [the projection multiplies the reconstructed matrix by its input](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/bcq_linear.py#L204-L211). [The custom gradient operation](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/grad_scale.py#L4-L13) leaves α unchanged in the forward pass and divides its gradient by `num_alpha`, which [is the group dimension](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/bcq_linear.py#L147-L150).

[anybcq/quantization/anybcq.py, L246–L253](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/anybcq.py#L246-L253) · commit `c316a4d06fc7714aa6b500b4d607a08ec6fe0b24`

```python
        for name, param in recon_block.named_parameters():
            param.requires_grad = False
        for module in recon_block.modules():
            if isinstance(module, BCQLinear):
                for idx in range(module.num_bit):
                    getattr(module, f"alpha{idx}").requires_grad = True
                if self.train_beta:
                    module.beta.requires_grad = True
```

[Every active α gets its stage learning rate](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/anybcq.py#L203-L225), including the scales associated with earlier planes. [Adam and cosine annealing](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/anybcq.py#L227-L231) are recreated for each fit. The [default reconstruction dtype is FP32](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/arguments.py#L127-L143). The example leaves β frozen at zero.

[anybcq/quantization/anybcq.py, L277–L282](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/anybcq.py#L277-L282) · commit `c316a4d06fc7714aa6b500b4d607a08ec6fe0b24`

```python
                if self.input_prob < 1.0:
                    input_q = torch.where(
                        torch.rand_like(input_q, dtype=input_q.dtype) < self.input_prob,
                        input_q,
                        input_fp,
                    )
```

The 0.5 setting mixes teacher and compressed inputs **element by element**. [The block receives the mixed tensor](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/anybcq.py#L300-L321) with position information, but its target remains the original block's output. [The MSE dispatch](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/loss.py#L52-L70) uses [an average of squared differences over all elements](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/loss.py#L4-L16). The relaxation branch adds zero. [The gradient clipping call](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/anybcq.py#L320-L327) receives `w_para`, which [starts empty and is separate from the optimizer's parameter list](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/anybcq.py#L200-L227). It cannot bound the fitted scales' gradients through that empty list.

## 5. Save the current fit, append one plane and recalibrate

**Main body.** [Algorithm 1, lines 10–16, p. 5](https://openreview.net/pdf?id=XPIEkFdEDi#page=5) starts the next coefficient at zero, initializes a new plane from the residual and updates all scales by least squares. Previously fixed planes must remain available to lower precisions.

[anybcq/utils/swap_linear.py, L262–L266](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/utils/swap_linear.py#L262-L266) · commit `c316a4d06fc7714aa6b500b4d607a08ec6fe0b24`

```python
            alpha = torch.cat(alpha_list, dim=2)  # shape [OC, IC, q]
            alpha = alpha.permute(1, 2, 0).contiguous()
            beta = child.beta.transpose(0,1).to(torch.half).to(alpha.device)
            setattr(child, f'alpha_{child.num_bit}', alpha.to(torch.half))
            setattr(child, f'beta_{child.num_bit}', beta)
```

[At the end of each fit](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/anybcq.py#L329-L336) the current precision's scales and offsets are saved under distinct names. For a three-bit stage this means `alpha_3` and `beta_3`. [The extension call](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/anybcq.py#L129-L140) again requests 20 rounds, and [the module walker](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/utils/swap_linear.py#L149-L161) forwards that count to the per-projection helper.

[The extension helper](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/utils/swap_linear.py#L183-L206) keeps all previously fitted signs, appends a zero coefficient, increments the precision and subtracts β from the original weight. Each round [creates a zero placeholder](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/utils/swap_linear.py#L214-L215) for the new plane.

[anybcq/utils/swap_linear.py, L221–L225](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/utils/swap_linear.py#L221-L225) · commit `c316a4d06fc7714aa6b500b4d607a08ec6fe0b24`

```python
        res = W_residual - _matmul_bits(Alpha,
                                          torch.cat([B_fixed, dummy_zero], dim=-1))
        B_new = res.sign()                              # (O,I_grp,G)

        B_concat = torch.cat([B_fixed, B_new.unsqueeze(-1)], dim=-1)  # (O,I_grp,G,3)
```

**Comparison.** Even after the first round, the residual excludes the current new plane. It uses the latest coefficients of the old planes. Algorithm 1 line 13 writes a dequantization of all p planes, which would also subtract the previous estimate of plane p after the first round. The release instead refits that plane's sign to the residual left by the other planes at every iteration.

[anybcq/utils/swap_linear.py, L228–L236](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/utils/swap_linear.py#L228-L236) · commit `c316a4d06fc7714aa6b500b4d607a08ec6fe0b24`

```python
        B2 = B_concat.reshape(H, G, layer.num_bit).transpose(1, 2)       # (H,3,G)  == Bt
        BtB = B2 @ B2.transpose(1, 2)                        # (H,3,3)
        Btw = B2 @ W_residual.reshape(H, G, 1)                   # (H,3,1)

        Alpha2 = batch_cg_torch(BtB.float(), Btw.float().squeeze(-1),
                                x=Alpha.float().reshape(H, layer.num_bit))       # (H,3)
        Alpha2 = torch.clamp(Alpha2, torch.finfo(torch.float16).min, 
                             torch.finfo(torch.float16).max).to(torch.float16)
        Alpha  = Alpha2.reshape(O, I_grp, layer.num_bit)
```

The solve updates **all** p coefficients together in FP32, then clamps and casts the result to FP16. [The final sign plane is appended and the current parameters updated](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/utils/swap_linear.py#L238-L248). The block returns to step 4 at this width. Thus the shared part is the prefix of binary planes. A new precision can change the effective contribution of even the first plane through its own scale set.


## 6. Convert the trained block into one checkpoint

**Main body.** [Figure 1 and Table 1, pp. 2–3](https://openreview.net/pdf?id=XPIEkFdEDi#page=3) motivate sharing the sign payload across precision levels. For one 128-weight group and precisions 2, 3 and 4, four shared planes require 512 bits. The separate α vectors contain 2 + 3 + 4 = 9 half-precision values, or 144 bits. This arithmetic describes the paper's sign and scale terms only. The release additionally represents per-width β values even in the zero-offset example.

[After all widths have been fitted](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/anybcq.py#L155-L162), the block is converted for inference. [The packer checks the input dimension](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/packer.py#L73-L80), maps signs to bits, and [groups 32 consecutive inputs for each plane and output](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/packer.py#L83-L93).

[anybcq/quantization/packer.py, L95–L100](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/quantization/packer.py#L95-L100) · commit `c316a4d06fc7714aa6b500b4d607a08ec6fe0b24`

```python
        out_shape = (IC // 32, B, OC)
        packed = self.__get_weight(out_shape, torch.int32)
        if packed.device != device:
            packed = packed.to(device)
        packed.copy_(packed64.to(torch.int32))
        return packed  # [IC/32, num_bit, OC]
```

For a zero residual, the expansion's `sign()` can return zero. The packer's integer cast of (0 + 1)/2 becomes bit zero, which decodes as −1. This is a potential difference for exactly zero residuals. The ordinary ±1 case maps directly.

[Module replacement](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/utils/swap_linear.py#L272-L304) copies a single packed tensor, the width-specific α and β tensors and any projection bias. [The inference layer](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/AnyBCQLinear.py#L32-L63) allocates these arrays plus a separate `q_bias` buffer. The forward path below supplies the selected β as the kernel offset. Actual checkpoint size also includes the unconverted model components.

[run_clm.py, L406–L413](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/run_clm.py#L406-L413) · commit `c316a4d06fc7714aa6b500b4d607a08ec6fe0b24`

```python
            anybcq_configs = {
                'seed_precision': model_args.n_bits_w,
                'parent_precision': model_args.n_bits_w+model_args.add_bits,
                'group_size': model_args.group_size,
                'arch_config': arch_config,
            }
            config.anybcq = anybcq_configs
            config.save_pretrained(training_args.output_dir)
```

The [save branch](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/run_clm.py#L399-L404) writes the model and tokenizer, then stores the precision bounds, grouping and architecture metadata. [Reload](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/AnyBCQForCausalLM.py#L42-L87) creates an empty architecture and [places compatible quantized layers](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/AnyBCQForCausalLM.py#L153-L173) before dispatching the saved tensors.

## 7. Follow three-bit inference to the actual memory reads

**Main body.** [§3.3 and Figure 3, pp. 6–7](https://openreview.net/pdf?id=XPIEkFdEDi#page=6) motivate fetching only the active planes and computing signed activation sums. [The precision setter](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/AnyBCQForCausalLM.py#L176-L179) changes every registered layer. [A per-call override](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/AnyBCQForCausalLM.py#L95-L118) sets one precision for the forward or generation call and restores the previous choice on return.

[anybcq/inference/AnyBCQLinear.py, L118–L128](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/AnyBCQLinear.py#L118-L128) · commit `c316a4d06fc7714aa6b500b4d607a08ec6fe0b24`

```python
        alpha = self._get_alpha(w_bits)    
        beta = self._get_beta(w_bits)    
        
        if x.numel() // self.in_features == 1:
            self.output.zero_()
            anybcq_gemv(
                x, self.output,
                self.qweight, alpha, beta,
                w_bits, self.max_prec, self.group_size
            )
            out = self.output
```

For one vector, [the plugin](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/plugin.py#L29-L39) passes both selected and maximum precision through [the compiled bindings](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/custom_kernel/bindings.cpp#L16-L17). [The CUDA launcher](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/custom_kernel/gemv.cu#L193-L219) enforces a batch and sequence length of one and validates the groupwise scale shape. [The launch](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/custom_kernel/gemv.cu#L157-L171) enters `nqmv_bias`.

[Eight half-precision activation values](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/custom_kernel/anybcq.cu#L46-L69) form the basis of [a shared table of 256 signed sums](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/custom_kernel/anybcq.cu#L71-L90). This is a lookup table of activation combinations. It contains no learned weight centroids. [The all-positive entry](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/custom_kernel/anybcq.cu#L101-L114) lets the kernel add the β contribution once.

[anybcq/inference/custom_kernel/anybcq.cu, L118–L125](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/custom_kernel/anybcq.cu#L118-L125) · commit `c316a4d06fc7714aa6b500b4d607a08ec6fe0b24`

```cuda
        for (int b = 0; b < precision; ++b) {
            __half2 t = __halves2half2(0, 0);
            
            #pragma unroll
            for (int kt = 0; kt < K_TILE_SIZE/32; ++kt) {
                // Use vectorized loads for weights
                const uint64_t w_pair = ((const uint64_t*)&bW[kt*max_num_bits*M + b*M + m])[0];
                const uint32_t w0 = (uint32_t)w_pair;
```

The loop bound is the selected precision. The stride between packed input blocks uses the maximum precision. Thus a three-bit request on a four-plane model reads plane indices 0, 1 and 2 and steps past the fourth. [Each 32-bit word is viewed as four bytes](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/custom_kernel/anybcq.cu#L128-L136). Those bytes select the four signed partial sums.

[anybcq/inference/custom_kernel/anybcq.cu, L140–L144](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/custom_kernel/anybcq.cu#L140-L144) · commit `c316a4d06fc7714aa6b500b4d607a08ec6fe0b24`

```cuda
            const __half2 a = ((const __half2*)&alpha[group_idx*precision*M + b*M + m])[0];
            acc = __hfma2(a, t, acc);
        }
        // Use vectorized atomic add for better performance
        atomicAdd((__half2*)&output[m], acc);
```

The α stride uses the **selected** width, consistent with a distinct three-bit tensor. The group products accumulate into the output. [Ordinary bias addition](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/AnyBCQLinear.py#L128-L134) follows.

**Multi-token path.** For a longer prefill or multiple input vectors, the same layer takes another branch.

[anybcq/inference/AnyBCQLinear.py, L93–L101](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/AnyBCQLinear.py#L93-L101) · commit `c316a4d06fc7714aa6b500b4d607a08ec6fe0b24`

```python
        B, T, _ = x.shape
        weight = anybcq_dequant(
            self.qweight, alpha, beta, w_bits, self.max_prec, self.group_size
        )

        x_flat = x.reshape(-1, self.in_features)
        y_flat = torch.matmul(x_flat, weight)

        return y_flat.reshape(B, T, self.out_features)
```

[The dequantizer](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/custom_kernel/anybcq.cu#L165-L181) reconstructs a dense half-precision matrix by adding or subtracting each selected α and then adding β. A conventional matrix multiply consumes it. The fused single-vector memory path therefore cannot be assumed for all of prefill.

## 8. Separate evaluation, timing and precision scheduling

**Main body.** [§4.1, p. 7](https://openreview.net/pdf?id=XPIEkFdEDi#page=7) specifies five-shot MMLU and zero-shot common-sense tasks. [The evaluator](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/run_eval.py#L39-L50) selects those two modes and [loads the checkpoint before evaluation](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/run_eval.py#L120-L137). [The task loop](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/evaluate/eval.py#L257-L285) explicitly sets each scalar precision and records separate results. This matters because [layer construction during reload](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/AnyBCQForCausalLM.py#L162-L171) initially passes the precision list to each layer, while [the forward check](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/AnyBCQLinear.py#L110-L119) expects one supported width.

The [throughput example](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/README.md#L123-L131) uses `--random_init`. [The generator selects a 2/3/4-bit backend with 128-wide groups](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/generate.py#L198-L208), then [skips checkpoint loading when that flag is true](https://github.com/naver-aics/anybcq/blob/c316a4d06fc7714aa6b500b4d607a08ec6fe0b24/anybcq/inference/generate.py#L222-L231). The timing example does not validate the trained reconstruction. Likewise, the [mixed-precision case study in §5, p. 10](https://openreview.net/pdf?id=XPIEkFdEDi#page=10) requires a policy for changing width as generation progresses. A fixed-width sweep or per-request setter supplies the mechanism but does not by itself implement that policy.

**Scope.** This reading verifies the training, packing, loading and dispatch choices statically. No downloaded code or CUDA kernels were run. Checkpoint equality across precision changes, achieved bandwidth, latency and evaluation scores remain unverified.
