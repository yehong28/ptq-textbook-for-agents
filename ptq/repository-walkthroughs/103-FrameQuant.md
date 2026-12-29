# FrameQuant | Which coefficients reach the packed checkpoint?

**Harshavardhan Adepu, Zhanpeng Zeng, Li Zhang and Vikas Singh.** *FrameQuant: Flexible Low-Bit Quantization for Transformers*, ICML 2024. [Paper](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf) · [Archived text](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf) · [Pinned source](https://github.com/vsingh-group/FrameQuant/tree/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37)

FrameQuant changes the coordinates in which a linear layer is quantized. The release passes through three distinct weight matrices. GPTQ fits coefficients in frame coordinates, the evaluation loop uses a dense matrix reconstructed from those coefficients, and the packer projects that dense matrix again. Following a single projection across those boundaries clarifies which accuracy and storage claims each step can support.

**Source boundary.** The checkout is `ptq/codebases/git-clones/vsingh-group/FrameQuant/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37` at commit `a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37`. This trace follows the Llama 2 7B example from calibration to reload. The paper's vision experiments and OPT results fall outside this entry point.

## 1. Capture the inputs that determine the loss

**Main body.** Equation (6) ([p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=4)) uses the activations produced by preceding quantized layers. Section 4.1 ([p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=6)) discusses sequential calibration for vision models. Section 4.4 ([p. 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=7), [p. 8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=8)) extends the comparison to language models with redundancy factors 1 and 1.1.

[scripts/run_llama.sh, L1–L1](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/scripts/run_llama.sh#L1-L1) · commit `a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37`

```bash
python llama.py /data/hf-llama-2-7b c4 --eval --new-eval --tff_transform --tff_redundancy 1.0 --wbits 2 --save
```

The README repeats this command and supplies a separate inference command ([README.md, L26–L40](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/README.md#L26-L40)). Its flags select two-bit weights and unit redundancy. Defaults give 128 samples of 2,048 tokens, seed zero, full-row asymmetric quantization, integer zero points, no activation ordering and no subdivision of each block into sequential projection groups ([llama.py, L190–L236](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/llama.py#L190-L236), [llama.py, L238–L276](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/llama.py#L238-L276)). The driver loads C4 windows sampled within long documents from the first training shard, then calls `llama_sequential` ([llama.py, L290–L302](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/llama.py#L290-L302), [datautils.py, L59–L84](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/datautils.py#L59-L84)). With the cache disabled, a temporary first block intercepts its inputs, attention mask and position IDs ([llama.py, L36–L75](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/llama.py#L36-L75)).

[llama.py, L86–L94](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/llama.py#L86-L94) · commit `a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37`

```python
        if args.true_sequential:
            sequential = [
                ['self_attn.k_proj', 'self_attn.v_proj', 'self_attn.q_proj'],
                ['self_attn.o_proj'],
                ['mlp.up_proj', 'mlp.gate_proj'],
                ['mlp.down_proj']
            ]
        else:
            sequential = [list(full.keys())]
```

The `else` branch groups every selected linear in one decoder block together. Hooks collect all of their statistics on the same pass before any of those matrices changes ([llama.py, L96–L128](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/llama.py#L96-L128)). For example, the down projection sees the block's original up and gate projections during collection. Once all its linears have been fitted, the driver runs the whole block again and swaps the input and output buffers for the next block ([llama.py, L141–L159](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/llama.py#L141-L159)). Thus quantization errors propagate between blocks during calibration.

[gptq.py, L56–L59](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/gptq.py#L56-L59) · commit `a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37`

```python
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())
```

`tmp` counts sequences before token positions are flattened into columns. Each hook adds a float32 matrix product to a float64 accumulator ([gptq.py, L30–L45](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/gptq.py#L30-L45)). The recurrence yields $2XX^\top/N$ for $N$ sequences, with all their token positions contributing to $X$.

## 2. Size and construct the frame

**Main body.** Section 2.2, Eq. (5) ([p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=4)) characterizes a tight fusion frame by its weighted sum of projections. For $k$ subspaces of dimension $\rho$ in dimension $d$, the redundancy is $k\rho/d$. Section 5.2 ([p. 8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=8)) discusses the Hadamard rotation.

[utils/quant_utils.py, L7–L10](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/utils/quant_utils.py#L7-L10) · commit `a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37`

```python
def get_tff_blks(name, d, tffs, l_den, tff_redundancy, dev='cpu'):
    if d not in tffs:
        l_tff = d // l_den 
        k_tff = round(d // l_tff * tff_redundancy)
```

The requested redundancy controls an integer count. At $d=4096$ and default `l_den=8`, the subspace dimension is 512. The example uses eight subspaces. Requesting 1.1 would round 8.8 up to nine, giving 4,608 coefficients and realized redundancy 1.125 on that axis.

[utils/construct_tff.py, L64–L70](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/utils/construct_tff.py#L64-L70) · commit `a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37`

```python
    tffs = []
    for _k in range(k):
        wt_mat = torch.as_tensor([2*math.pi*(_k)*_n/k for _n in range(n)])
        tffs.append(torch.polar(tff_lxn, wt_mat))
    # tffs = torch.stack(tffs,0) * math.sqrt(l/n)
    tffs = torch.stack(tffs,0) * math.sqrt(1/k)
    return tffs, block_indices
```

The constructor fills a sparse magnitude pattern, applies complex phases with a $1/\sqrt{k}$ factor, then embeds real and imaginary parts in real blocks ([utils/construct_tff.py, L31–L61](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/utils/construct_tff.py#L31-L61), [utils/construct_tff.py, L72–L83](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/utils/construct_tff.py#L72-L83)). The caller halves both dimensions for the complex construction, extracts the nonzero blocks and caches them by original width. The layer gets input and output frame blocks and a seed equal to the global seed plus the running linear count ([utils/quant_utils.py, L15–L36](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/utils/quant_utils.py#L15-L36)).

[utils/quant_utils.py, L43–L50](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/utils/quant_utils.py#L43-L50) · commit `a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37`

```python
    n,d = w.shape
    if not d & (d-1):
        for i in range(1):
            g = torch.Generator(device=dev) # use this to store the seed for later
            g.manual_seed(seed+i)
            di = torch.randint(0,2,(d,), device=dev,generator=g)
            di = 2*di-1
            w = norm_hadamard_transform(w * di)
```

For a power-of-two width the entire row receives seeded random signs and a normalized Hadamard transform. Width 11,008 instead factors as $43\times256$, so 43 chunks share one vector of 256 signs and undergo separate transforms ([utils/quant_utils.py, L38–L41](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/utils/quant_utils.py#L38-L41), [utils/quant_utils.py, L51–L61](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/utils/quant_utils.py#L51-L61), [fast-hadamard-transform/fast_hadamard_transform/fast_hadamard_transform_interface.py, L16–L41](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/fast-hadamard-transform/fast_hadamard_transform/fast_hadamard_transform_interface.py#L16-L41)). The subsequent frame product contracts the local blocks and permutes the result into coefficient order.

[utils/quant_utils.py, L63–L69](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/utils/quant_utils.py#L63-L69) · commit `a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37`

```python
    if Proj is not None:
        w = torch.einsum("ujd,ukj->ukd", w.T.contiguous().view(-1,Proj.shape[-1],w.shape[0]), Proj.to(dev))
        w = w.permute(1,0,2) # to get the shape (k,u,d)
        d = w.shape[-1]
        w = w.contiguous().view(-1,d).transpose(0,1)

    return w
```

This distinction matters during packing. Passing `Proj=None` skips the final contraction while retaining the randomized Hadamard transform.

## 3. Move both the weights and curvature into coefficient coordinates

**Main body.** Equations (7)–(9) and Algorithm 1 ([p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=5)) define $D=P_\ell^\top\Theta P_{\ell-1}$, $C=P_{\ell-1}^\top A_{\ell-1}$ and the reconstruction loss $\|(D-\widehat D)C\|_F^2$. In these coordinates the relevant input statistic is $CC^\top$.

[gptq.py, L74–L80](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/gptq.py#L74-L80) · commit `a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37`

```python
            W = tff_project(W, self.quantizer.l_seed*10000+1234, self.P_prev_T, dev)
            W = tff_project(W.T, self.quantizer.l_seed*10000+4321, self.P_l_T, dev)
            W = W.T

            H = tff_project(H, self.quantizer.l_seed*10000+1234, self.P_prev_T, dev)
            H = tff_project(H.T, self.quantizer.l_seed*10000+1234, self.P_prev_T, dev)
            H = H.T
```

The two calls on the weight apply the input and output transforms to different axes by transposition. Both calls on the curvature use the input transform and the same input seed. This computes the transformed Gram matrix directly, avoiding storage of the entire projected calibration set. Before either transform, the code rescales the original Gram matrix by $d/(\operatorname{tr}H+10^{-8})$ and adds $0.01I$ ([gptq.py, L66–L71](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/gptq.py#L66-L71)). The identity contribution is therefore projected along with the data. At redundancy above one, projection alone cannot produce full rank in the enlarged space.

## 4. Fit a row grid before clipping and compensating errors

**Main body.** Algorithm 1, lines 2–4, and the surrounding discussion ([p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=5)) propose clipping coefficients two standard deviations from their mean before modified GPTQ. The printed third line also shows a leading $2\sigma$ multiplying the clipped value. The code implements the prose with a direct clamp.

[gptq.py, L86–L95](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/gptq.py#L86-L95) · commit `a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37`

```python
        if not self.quantizer.ready():
            self.quantizer.find_params(W, weight=True)

        # 2sigma clip the weights
        xvar = W.var(dim=1, keepdim=True)
        xstd = torch.sqrt(xvar)
        clip_scale = 2*xstd
        clip_zero = W.mean(dim=1, keepdim=True)

        W = torch.clamp(W, min=clip_zero-clip_scale, max=clip_zero+clip_scale)
```

The layer configures per-channel parameters with `x_sigma=2` and no MSE search ([llama.py, L99–L112](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/llama.py#L99-L112), [quant.py, L40–L62](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/quant.py#L40-L62)). Weight rows remain separate ([quant.py, L147–L164](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/quant.py#L147-L164)). Hence the statistics here come from the original projected rows, before clipping. The explicit clamp fixes the multiplier at two even if the grid parameter `x_sigma` changes.

[quant.py, L179–L188](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/quant.py#L179-L188) · commit `a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37`

```python
		xvar = x.var(dim=1,	keepdim=True)
		xstd = torch.sqrt(xvar)
		self.scale = self.x_sigma*xstd/(self.maxq/2)

		if self.sym:
			self.zero =	torch.full_like(self.scale,	(self.maxq + 1)	/ 2)
		else:
			self.zero =	(1 - x.mean(dim=1, keepdim=True) / (2*xstd)) * self.maxq/2
			if not self.use_float_bias:
				self.zero =	torch.round(self.zero)
```

With two bits the scale is $s=4\sigma/3$ and the zero point is $\operatorname{round}(1.5(1-\mu/(2\sigma)))$. The integer-bias quantizer rounds $w/s$, adds the zero point, clamps to $[0,3]$, then decodes ([quant.py, L26–L30](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/quant.py#L26-L30)). For a zero-mean nonconstant row, ties-to-even gives zero point 2 and decoded levels $-2s,-s,0,s$. The all-zero extrema adjustment above these lines leaves the variance division unguarded for a constant row ([quant.py, L166–L181](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/quant.py#L166-L181)).

[gptq.py, L126–L132](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/gptq.py#L126-L132) · commit `a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37`

```python
        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H += H + damp * torch.eye(self.columns, device=H.device)
        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H
```

After handling zero diagonal entries ([gptq.py, L105–L121](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/gptq.py#L105-L121)), the code forms $2H+\mathrm{damp}\,I$. Up to an overall factor this gives a second diagonal shift of 0.5% of the projected mean diagonal at the default `percdamp=.01`. This shift acts in coefficient coordinates, so it can lift null directions left by the earlier projected regularizer.

[gptq.py, L165–L175](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/gptq.py#L165-L175) · commit `a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37`

```python
                Q1[:, i] = q
                Losses1[:, i] = (w - q) ** 2 / d ** 2

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1

            Q[:, i1:i2] = Q1
            Losses[:, i1:i2] = Losses1 / 2

            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
```

The upper Cholesky factor of the inverse supplies the pivot $d$ and the row used to distribute each error. The implementation updates remaining columns inside a 128-column block immediately, then applies the accumulated correction to later blocks. The 128-column scheduling unit is independent of quantization group size. The full-row grid stays fixed throughout this example ([gptq.py, L61–L63](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/gptq.py#L61-L63), [gptq.py, L134–L164](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/gptq.py#L134-L164)).

## 5. Follow the matrix used for perplexity

**Main body.** Algorithm 1, line 5 ([p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=5)) retains $\widehat D$. Section 3.2 ([p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=6)) and Figure 3 ([p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=5)) analyze inputs, multiply by the quantized coefficient matrix and synthesize outputs. For fixed transforms, associativity also allows constructing $P_\ell\widehat D P_{\ell-1}^\top$ before applying it to the inputs.

[gptq.py, L194–L202](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/gptq.py#L194-L202) · commit `a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37`

```python
        if tff_transform:
            w = self.layer.weight.data.clone().to(torch.float32)
            P_prev_T = self.P_prev_T.to(w.device)
            P_l_T = self.P_l_T.to(w.device)
            #################################################3
            # inverting TFF projections
            w = inv_tff(w, self.quantizer.l_seed*10000+1234, P_prev_T, dev)
            w = inv_tff(w.T, self.quantizer.l_seed*10000+4321, P_l_T, dev)
            w = w.T
```

The code first casts decoded coefficients to the layer dtype ([gptq.py, L186–L191](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/gptq.py#L186-L191)). The two synthesis calls apply the transposed frame operations and reverse the Hadamard and sign steps with the fitting seeds ([utils/quant_utils.py, L71–L100](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/utils/quant_utils.py#L71-L100)). The dense reconstructed weight replaces the parameter ([gptq.py, L204–L207](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/gptq.py#L204-L207)). This path includes neither the optional Wiener filter nor the linear program discussed in Section 3.1 ([p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=5), [p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=6)). Its unit redundancy also falls outside the $r>1$ premise of that section's redundancy argument.

The evaluation loop runs on these ordinary dense layers. With `--new-eval` it selects WikiText-2, PTB-new and C4-new and records perplexities from shifted next-token cross-entropy ([llama.py, L304–L327](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/llama.py#L304-L327), [datautils.py, L160–L185](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/datautils.py#L160-L185), [utils/eval_utils.py, L78–L99](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/utils/eval_utils.py#L78-L99)). Only afterward does `--save` enter the following sequence.

[llama.py, L333–L338](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/llama.py#L333-L338) · commit `a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37`

```python
        torch.save(model.state_dict(), os.path.join(exp_dir, 'fake_quantized_model.ckpt'))
        # save the quantizers
        torch.save(quantizers, os.path.join(exp_dir, 'quantizers.pt'))
        # save the packed the model
        llama_pack3(model, quantizers, args.l_den, args.tff_redundancy, args.wbits, tffs=tffs)
        torch.save(model.state_dict(), os.path.join(exp_dir, 'packed_model.ckpt'))
```

The first state dictionary captures the dense model that was evaluated. The quantizer objects are saved separately. The last file is made after module replacement and packing. All three use the timestamped experiment directory ([llama.py, L284–L288](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/llama.py#L284-L288)), which the reload command must identify.

## 6. Check whether packing preserves the fitted coefficients

**Main body.** Section 4.5 and Section 5.1 ([p. 8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=8)) discuss fractional bits per weight and storage. The matrix shape and the identity of the coefficients in Algorithm 1 determine how those numbers apply to an artifact.

[quant.py, L279–L285](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/quant.py#L279-L285) · commit `a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37`

```python
		W =	tff_project(wt.type(P_l_T.type()).to(DEV), quantizer.l_seed+1234, P_prev_T,	DEV)
		W =	tff_project(W.T, quantizer.l_seed+4321,	None, DEV)
		W =	W.T
		int_wt = (W) / quantizer.scale.to(DEV) + quantizer.zero.to(DEV)
		int_wt = torch.clamp(torch.round(int_wt), min=0, max = quantizer.maxq).type(torch.int).ravel()
		# pack weights
		self.qweight = packbit.pack_fn(int_wt, self.wbits).to('cpu')
```

`llama_pack3` keeps references to the dense layers, replaces selected modules with `Quant3Linear` and passes each old layer and fitted quantizer into `pack` ([llama.py, L166–L175](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/llama.py#L166-L175), [quant.py, L248–L276](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/quant.py#L248-L276)). Two changes separate the new codes from the fitted coefficients.

1. For layer seed $a$, fitting used $10000a+1234$ and $10000a+4321$. Packing uses $a+1234$ and $a+4321$. Since the counter starts at zero and increments before frame assignment ([llama.py, L79–L82](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/llama.py#L79-L82), [llama.py, L99–L116](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/llama.py#L99-L116)), the first linear uses 11234 and 14321 during fitting, then 1235 and 4322 during packing.
2. The second call passes `None` for the output frame, retaining its signed Hadamard step only. The packer rounds again using the original row scales and zeros. It stores half-precision scales, packed zeros, seeds and original dimensions ([quant.py, L288–L296](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/quant.py#L288-L296)). The CUDA kernel interleaves sixteen two-bit codes per 32-bit word by strided addressing ([packbit/extension/cuda_kernel.cu, L22–L45](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/packbit/extension/cuda_kernel.cu#L22-L45), [packbit/extension/cuda_kernel.cu, L60–L78](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/packbit/extension/cuda_kernel.cu#L60-L78)).

For a square $4096\times4096$ projection the example's unit redundancy keeps the shapes compatible despite those changes. With requested redundancy 1.1 and the same denominator, fitting would produce $4608^2$ coefficients, or $2(4608/4096)^2=2.53125$ bits per original weight if every coefficient were stored at two bits before metadata. The replacement constructor expands only the input dimension ([quant.py, L327–L341](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/quant.py#L327-L341)). Packing would produce 4,096 output rows and try to divide them by 4,608 fitted row scales at line 282. Those dimensions cannot broadcast. This shape calculation concerns the public defaults and a changed redundancy flag. It does not measure the paper's 2.2-bit checkpoint.

## 7. Reload and identify the actual multiplication

**Main body.** Section 5.2 ([p. 8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/adepu24a/adepu24a.pdf#page=8)) considers the cost of transforming compressed weights back for inference. The release reconstructs the weight during each forward call.

[quant.py, L301–L314](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/quant.py#L301-L314) · commit `a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37`

```python
		wt = packbit.unpack_fn(self.qweight, self.wbits, out_size * inp_size).to(torch.float32)
		zero = packbit.unpack_fn(self.zeros, self.wbits, out_size).to(torch.float32).reshape(-1,1)
		# fake quant weights
		wt = wt.reshape(out_size, inp_size)
		wt = (wt - zero) * self.scale.to(torch.float32)
		# compute projs
		l_n, p_n = wt.shape
		for	_d in (l_n,	p_n):
			get_tff_blks('', _d, projs,	self.l_den, self.tff_redundancy, DEV)
		P_l_T, P_prev_T	= projs[l_n], projs[p_n]
		# inv tff transform
		wt = inv_tff(wt, self.l_seed.item()+1234, P_prev_T, DEV)
		wt = inv_tff(wt.T, self.l_seed.item()+4321, None, DEV)
		wt = wt.T
```

The loader builds a model from the Llama configuration, replaces eligible linears except `lm_head` and reads the packed state dictionary ([inference.py, L40–L61](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/inference.py#L40-L61)). The inference parser defaults to `l_den=16` ([inference.py, L63–L84](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/inference.py#L63-L84)), while fitting defaults to eight. Equal input widths at unit redundancy can hide this mismatch. At width 4,096 the loader requests 16 subspaces of dimension 256 instead of eight of dimension 512. Regenerating the fitting configuration requires explicitly supplying `--l_den 8`. Even that leaves the second rounding and seed changes above.

[quant.py, L318–L324](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/quant.py#L318-L324) · commit `a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37`

```python
	def	forward(self, x):
		out_size = self.scale.shape[0]
		inp_size = len(self.qweight) * 32 //(2*out_size)
		unpacked_wt	= self.unpack(out_size,	inp_size, tffs)

		out = nn.functional.linear(x, unpacked_wt.type(x.type()), self.bias.type(x.type()))
		return out
```

The input-width formula hardcodes two bits. Unpacking regenerates blocks from the decoded dimensions, reverses the packing transforms and supplies a floating-point weight to the ordinary linear operation. The reload example requests two WikiText-2 windows ([inference.py, L95–L110](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/inference.py#L95-L110)). Its timer includes moving decoder blocks to and from the device and stops before the final norm and language head ([utils/eval_utils.py, L57–L80](https://github.com/vsingh-group/FrameQuant/blob/a6fece79c082b12dec7b4fd0c8ed76bb8a6ecc37/utils/eval_utils.py#L57-L80)). A numerical comparison of dense and reloaded outputs would be needed to establish parity.

**Verification limits.** The evidence is a static trace of the pinned files plus arithmetic on seeds, dimensions and grid levels. No downloaded implementation, CUDA extension, model or benchmark was executed.
