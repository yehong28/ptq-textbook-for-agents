# QuIP | Which coordinates get rounded to two bits?

**Jerry Chee, Yaohui Cai, Volodymyr Kuleshov and Christopher De Sa.** *QuIP: 2-Bit Quantization of Large Language Models With Guarantees*, NeurIPS 2023. [Paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf) · [Archived text](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf) · [Pinned source](https://github.com/Cornell-RelaxML/QuIP/tree/ac92cfc7a22f6100009e2caf53bb72257d3f3184)

A QuIP matrix has four possible scalar values **in its transformed coordinates** at two bits. Undoing the rotation mixes those coordinates, so the weight array visible to an ordinary OPT layer can contain many more than four distinct values. This distinction matters both for the error calculation and for the size of a saved checkpoint.

**Source boundary.** The checkout is `ptq/codebases/QuIP` at commit `ac92cfc7a22f6100009e2caf53bb72257d3f3184`. The walkthrough instantiates the README's OPT-125M/C4 template with `--quant ldlq`, takes the supported two-bit setting, and leaves the optional greedy, lazy and stochastic switches at their defaults. The README template itself demonstrates four bits. The Llama, zero-shot and standalone equivalence scripts are separate entry points.

## 1. Select both halves of QuIP

**Main body.** Section 6 ([p. 8](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=8)) defines QuIP as LDLQ together with incoherence processing. QuIP-RG additionally reorders columns by Hessian diagonal and performs greedy refinement. Algorithm 3 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=7)) places the rounding pass between Algorithms 1 and 2.

[README.md, L22–L23](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/README.md#L22-L23) · commit `ac92cfc7a22f6100009e2caf53bb72257d3f3184`

```bash
# Run a quantization method with Incoherence Processing
CUDA_VISIBLE_DEVICES=0 python opt.py facebook/opt-125m c4 --wbits 4 --quant <quantmethod> --incoh_processing --save <savename>
```

[opt.py, L592–L597](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L592-L597) · commit `ac92cfc7a22f6100009e2caf53bb72257d3f3184`

```python
    if args.incoh_processing:
        args.pre_gptqH   = True
        args.pre_rescale = True
        args.pre_proj    = True
        args.proj_extra  = 1
        args.qfn         = 'b'
```

**What runs.** The switch activates diagonal scaling, projection, Hessian damping and the range rule `b`. The rounding algorithm is an independent choice. The parser defaults to nearest rounding and 16 bits, and the entry point only quantizes below 16 ([opt.py, L511–L527](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L511-L527), [opt.py, L606–L622](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L606-L622)). The selected `ldlq` branch constructs a `Balance` object for each matrix and passes it the bit count, number of passes and stochastic flag ([opt.py, L117–L129](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L117-L129), [opt.py, L577–L588](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L577-L588)).

**Which projection.** The macro assigns `args.proj_extra`. The parser and caller use `args.pre_proj_extra`, which remains zero ([opt.py, L545–L550](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L545-L550), [opt.py, L154–L157](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L154-L157)). Thus this command picks the blocked, permuted butterfly. An explicit `--pre_proj_extra 1` selects the variant with one shared block per factor ([method.py, L161–L169](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L161-L169)). The distinction is visible in the number of independent orthogonal matrices sampled at each stage ([method.py, L34–L43](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L34-L43)).

## 2. Estimate a second moment for every projection before editing the block

**Main body.** Equation (1) ([p. 2](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=2), [p. 3](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=3)) weights the error by the input second moment H. Section 6 ([p. 8](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=8)) uses 128 C4 windows of 2,048 tokens, with inputs taken from the already quantized prefix.

The driver derives the context length from the model configuration and defaults to 128 samples, seed zero and damping fraction 0.01 ([opt.py, L23–L26](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L23-L26), [opt.py, L498–L510](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L498-L510)). The C4 loader samples documents from the first training shard until a tokenized document exceeds the window length, then slices a random span ([datautils.py, L59–L90](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/datautils.py#L59-L90), [datautils.py, L180–L190](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/datautils.py#L180-L190)). A temporary first block captures the embedded inputs and attention mask, deliberately raising a caught exception to stop execution ([opt.py, L49–L73](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L49-L73)). The recursive search starts inside each decoder block ([opt.py, L92–L100](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L92-L100), [modelutils.py, L7–L16](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/modelutils.py#L7-L16)).

[opt.py, L138–L145](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L138-L145) · commit `ac92cfc7a22f6100009e2caf53bb72257d3f3184`

```python
        handles = []
        for name in subset:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0),
                            attention_mask=attention_mask)[0]
        for h in handles:
            h.remove()
```

[method.py, L118–L123](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L118-L123) · commit `ac92cfc7a22f6100009e2caf53bb72257d3f3184`

```python
        self.nsamples += tmp
        inp = inp.to(torch.float64)
        self.H.add_(inp.matmul(inp.t()))

    def post_batch(self):
        self.H = (self.H / self.nsamples).to(torch.float32)
```

**Normalization and order.** The hook reshapes [batch, tokens, features] into [features, batch × tokens] and counts the batch dimension before flattening ([method.py, L92–L109](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L92-L109), [opt.py, L131–L136](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L131-L136)). The FP64 accumulator is divided by the number of sequences and cast to FP32. At length 2,048 this is 2,048 times the usual token mean. A positive global multiplier leaves the minimizer of Eq. (1) unchanged, and the next step normalizes H. Because the hooks are removed before the first weight edit, the projections within one block all see that block's original forward pass. The next block will see its quantized predecessor.

## 3. Balance columns, mix coordinates, then finish regularization

**Main body.** Algorithm 1, lines 2–5 ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=5)) adds a diagonal ridge, computes a fourth-root scale, and rotates both W and H. Sections 4.1–4.2 ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=6)) explain two-factor orthogonal transforms and random permutations.

[method.py, L147–L151](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L147-L151) · commit `ac92cfc7a22f6100009e2caf53bb72257d3f3184`

```python
            scaleWH = (diagH / diagW2).sqrt().sqrt().to(torch.float32)
            scaleWH = scaleWH.clamp(min=1e-8)
            w *= scaleWH[None,:]
            H /= scaleWH[None,:]
            H /= scaleWH[:,None]
```

For input coordinate j the multiplier is the fourth root of H[j,j] divided by the squared norm of column j, with the quotient inside the root. Multiplying W on the right by this diagonal and dividing H on both axes preserves the quadratic form when the error transforms with W. The implementation first divides H by its largest absolute entry and clamps both diagonals below at 10⁻⁸ ([method.py, L139–L146](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L139-L146)). It saves the scale on CPU and writes the rescaled weights back in the layer dtype ([method.py, L152–L156](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L152-L156)).

[method.py, L173–L178](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L173-L178) · commit `ac92cfc7a22f6100009e2caf53bb72257d3f3184`

```python
            H = H * (H.shape[0] / (torch.trace(H) + 1e-8)) + 1e-2 * torch.eye(H.shape[0], device=w.device)
            H = H.to(torch.float32)
            w = U @ w @ V.T
            H = V @ H @ V.T
            self.projU = U.cpu()
            self.projV = V.cpu()
```

[method.py, L185–L190](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L185-L190) · commit `ac92cfc7a22f6100009e2caf53bb72257d3f3184`

```python
            dead = torch.diag(H) == 0
            H[dead, dead] = 1
            w[:, dead] = 0
            damp = percdamp * torch.mean(torch.diag(H))
            diag = torch.arange(self.columns, device=self.dev)
            H[diag, diag] += damp
```

**A different order from Algorithm 1.** The rescaling above happens before either ridge. The projection code normalizes H to approximately unit mean diagonal and adds 0.01 I before the similarity transform. After rotation, the GPTQ-style path handles zero diagonal entries, then adds the user-specified fraction of the new mean diagonal. For a nonzero matrix with negligible normalization epsilon and no dead columns, the default second addition is approximately 0.0101 I. Since V is orthogonal, the two ridges total approximately 0.0201 I in the normalized basis. Changing `--percdamp` alone leaves the first ridge intact.

**How the random factors enter.** Prime factors are split between two products. The code applies the two stages and permutations to an identity matrix, materializing full U and V before dense multiplication ([method.py, L16–L35](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L16-L35), [method.py, L46–L72](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L46-L72)). The selected command seeds Python's C4 sampler. The NumPy/PyTorch seed helper is defined separately ([datautils.py, L5–L8](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/datautils.py#L5-L8), [datautils.py, L75–L77](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/datautils.py#L75-L77)) and this entry path does not call it before drawing SciPy matrices and PyTorch permutations. The calibration flag alone therefore provides no guarantee of repeatable projection draws.

## 4. Map the transformed tensor to the finite grid

**Main body.** Algorithm 1, lines 6–7 and Algorithm 2, line 2 ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=5)) use a Frobenius-norm scale and an affine map between real values and unsigned integer coordinates. Section 4.2 ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=6)) motivates replacing an extreme-value range by a magnitude statistic after mixing the coordinates.

[vector_balance.py, L521–L527](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/vector_balance.py#L521-L527) · commit `ac92cfc7a22f6100009e2caf53bb72257d3f3184`

```python
    elif qfn == 'b':
        scale = 2.4 * w.square().mean().sqrt() + 1e-16
        wr = w / scale
        wr = torch.clamp(((wr+1)/2) * maxq, 0, maxq)
        wr = round_vecbal_Hsort(
            wr, H, nbits, npasses, unbiased=unbiased, qmethod=qmethod,
            lazy_batch=lazy_batch)
```

Although the caller configures `perchannel=True`, range rule `b` clears the ordinary scale and zero-point fields ([quant.py, L31–L55](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/quant.py#L31-L55), [quant.py, L138–L142](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/quant.py#L138-L142)). The active code recomputes a single RMS over the entire transformed matrix and fixes the paper's ρ at 2.4. At two bits, `maxq` is 3. The pre-rounding values lie in [0,3] after clipping. Inverting the map gives the levels −s, −s/3, s/3 and s for scale s. An exact zero is halfway between the two inner levels. Its final assignment also depends on the preceding rounding errors.

## 5. Resolve the triangular orientation before tracing the feedback

**Main body.** Equations (2)–(4) in Section 3.1 ([p. 3](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=3)) use a strictly upper feedback matrix and forward column order. Read Algorithm 3, line 2 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=7)) together with Eq. (4). The latter gives the symmetric product with a transpose, which is the relationship implemented by Cholesky.

[vector_balance.py, L171–L173](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/vector_balance.py#L171-L173) · commit `ac92cfc7a22f6100009e2caf53bb72257d3f3184`

```python
    L = torch.linalg.cholesky(H)
    L = L @ torch.diag(1/torch.diag(L))
    L = L - torch.eye(d, device=L.device)
```

[vector_balance.py, L176–L180](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/vector_balance.py#L176-L180) · commit `ac92cfc7a22f6100009e2caf53bb72257d3f3184`

```python
    else:
        eta = 0.5 * torch.ones(w.shape).to(w.device)
    w_hat = w.clone()
    for i in reversed(range(d)):
        w_hat[:,i] = torch.clamp(torch.floor(w[:,i] + (w[:,i:] - w_hat[:,i:]) @ L[i:,i] + eta[:,i]), min=0, max=2**nbits-1)
```

**Why the loop runs backwards.** If C is the lower Cholesky factor and T its diagonal matrix, the first excerpt forms L = C T⁻¹ − I. Thus H = (I + L) T² (I + L)ᵀ, with L strictly lower triangular. Only rows below i in column i contribute to the correction, so the already rounded columns are to the right. Reversing the coordinate labels turns this into the paper's forward convention. Factoring in a different order can change the discrete answer on the same unpermuted input.

**Two-coordinate check.** Let the transformed grid input be (1.4, 1.4) and L[1,0] = 0.5. With the default offset 0.5 the right coordinate rounds to 1. Its residual 0.4 adds 0.2 to the left, which rounds to 2. Independent nearest rounding would return (1, 1). This arithmetic illustrates the sign and traversal without executing the implementation.

**Variants.** The dispatcher forwards `npasses=0` despite the helper's default of nine ([vector_balance.py, L155–L167](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/vector_balance.py#L155-L167), [vector_balance.py, L441–L466](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/vector_balance.py#L441-L466)). The stochastic option replaces the constant offset with a uniform draw, and this routine rejects simultaneous greedy passes. The RG variant sorts the diagonal ascending before the reverse sweep, then scatters columns back ([vector_balance.py, L139–L152](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/vector_balance.py#L139-L152)). Positive pass counts enable reverse coordinate updates, clipping and a fixed-point test ([vector_balance.py, L182–L199](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/vector_balance.py#L182-L199)). Merely selecting RG with the CLI default leaves the greedy loop empty.

## 6. Restore dense weights and check the basis of the reported loss

**Main body.** Algorithm 2 ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=5)) undoes the affine map, rotation and column scaling. Equation (1) ([p. 2](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=2)) pairs a weight error and H in the same coordinates.

[vector_balance.py, L528–L530](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/vector_balance.py#L528-L530) · commit `ac92cfc7a22f6100009e2caf53bb72257d3f3184`

```python
        wr = (wr / maxq) * 2 - 1
        wr = wr * scale
        return wr.half()
```

[bal.py, L44–L48](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/bal.py#L44-L48) · commit `ac92cfc7a22f6100009e2caf53bb72257d3f3184`

```python
        self.layer.weight.data = quant_w
        self.postproc()
        # print('time %.2f' % (time.time() - tick))
        self.time = time.time() - tick
        self.error_compute(w, quant_w)
```

The returned half-precision array is still in the rotated basis. The postprocessor uses the stored U and V, computes Uᵀ Ŵ V, then divides each input column by its saved scale. It also reverses the congruence transform and diagonal scaling of H ([method.py, L195–L214](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L195-L214)). The ridge and global normalizations remain. Temporary projection data and H are later freed ([method.py, L216–L226](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L216-L226)).

[method.py, L228–L233](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L228-L233) · commit `ac92cfc7a22f6100009e2caf53bb72257d3f3184`

```python
    def error_compute(self, full_W, quant_W):
        full_W = full_W.float()
        quant_W = quant_W.float()
        self.error = ((full_W - quant_W) @ self.H.type(torch.float)
                      @ (full_W - quant_W).T).trace().item()
        self.Hmag = self.H.max().item()
```

**Diagnostic caveat.** The local `w` was cloned after preprocessing and `quant_w` is the transformed tensor returned by the rounding routine ([bal.py, L21–L43](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/bal.py#L21-L43)). Postprocessing reassigns the layer's weight data and changes `self.H` before this error call. The trace therefore pairs transformed weight arguments with the postprocessed H. To audit Eq. (1), compare both weights and H before postprocessing, or retain matching original and restored weights with the original second moment. The driver's diagnostic cannot by itself establish the paper's proxy loss in either basis.

## 7. Replay, save and evaluate

**Main body.** Section 6 ([p. 8](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=8)) specifies blockwise replay. The throughput comparison on [p. 10](https://proceedings.neurips.cc/paper_files/paper/2023/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf#page=10) describes a quantized matrix–vector kernel with additional PyTorch processing.

[opt.py, L172–L176](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L172-L176) · commit `ac92cfc7a22f6100009e2caf53bb72257d3f3184`

```python
        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0),
                            attention_mask=attention_mask)[0]

        layers[i] = layer.cpu()
```

[opt.py, L644–L646](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L644-L646) · commit `ac92cfc7a22f6100009e2caf53bb72257d3f3184`

```python
    if args.save:
    #     opt_pack3(model, quantizers)
        torch.save(model.state_dict(), args.save)
```

The replay replaces the earlier outputs. Swapping the two buffers feeds those results to the next block ([opt.py, L177–L183](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L177-L183)). After the sweep the driver saves the model state. The packing call is commented out. Reload constructs a standard half-precision OPT model and loads the state into it ([opt.py, L350–L381](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L350-L381), [opt.py, L599–L605](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L599-L605)). Consequently this path stores dense restored values. Recovering two-bit storage would require a representation of the integer codes together with the scales and transformation information.

Unless `--proxy_only` is set, the driver evaluates WikiText2, PTB-new and C4-new ([opt.py, L648–L656](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L648-L656)). It uses complete windows, runs blocks sequentially and exponentiates the mean shifted-token cross-entropy ([opt.py, L194–L203](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L194-L203), [opt.py, L258–L299](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L258-L299)). This path tests the model's reconstructed values. The commented benchmark block ([opt.py, L634–L642](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L634-L642)) cannot establish the paper's throughput result.

**Verification limits.** Static code and paper comparison only. The grid, ridge and two-coordinate calculations above are independent arithmetic. No model, downloaded code, equivalence harness, CUDA extension or benchmark was run.
