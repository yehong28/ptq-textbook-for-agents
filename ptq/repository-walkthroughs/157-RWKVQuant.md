# 157 · RWKVQuant: Quantizing the RWKV Family with Proxy Guided Hybrid of Scalar and Vector Quantization

[ICML 2025 manuscript](https://raw.githubusercontent.com/mlresearch/v267/main/assets/xu25at/xu25at.pdf) · [Local manuscript text](https://raw.githubusercontent.com/mlresearch/v267/main/assets/xu25at/xu25at.pdf) · [xuchen-dev/RWKVQuant at `1652bd047e59f22e96d91edf706a9536860f874b`](https://github.com/xuchen-dev/RWKVQuant/tree/1652bd047e59f22e96d91edf706a9536860f874b)

RWKVQuant asks which weight tensors benefit from a learned codebook and how calibration should weight the error in an elementwise product. In the RWKV-7 release these questions lead to two different passes through each recurrent block. The proxy used for ordinary projections and the statistic used for multiplication weights have to be identified separately.

## 1. Trace the example into the two passes

**Main body.** [§3.1, pp. 3–5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/xu25at/xu25at.pdf#page=3) selects uniform scalar quantization or learned vector quantization per tensor. [§3.2, pp. 5–6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/xu25at/xu25at.pdf#page=5) specializes the latter for elementwise multiplication. The documented command selects RWKV-7 and supplies three bits for weight indices, dimension one for each codeword, eight-bit centroid quantization and 100 clustering iterations.

[README.md L31–31](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/README.md#L31-L31)

```bash
python rwkv_7.py ckpt/RWKV-x070-Pile-168M-20241120-ctx4096.pth --columns-per-group 32 --use-vq --kmeans-iters 100 --kmeans-init-method mahalanobis --hessian-weighted-lookups --include-m-step --wbits 3 --vq-dim 1 --groupsize 64 --use_incoherent --incoherent_param 8 --codebook-bitwidth 8 --svd-rank 0.5 --reset_vq --mq_mse --mask_q --quant_mul --quant_conv
```

The launcher requests 128 samples by default ([rwkv_7.py L286–289](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/rwkv_7.py#L286-L289), [rwkv_7.py L397–406](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/rwkv_7.py#L397-L406)). The dataset helper splits each LAMBADA test string at its last space and takes the first requested records ([models/rwkv_v7.py L541–547](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/models/rwkv_v7.py#L541-L547)). Only the prefixes pass to the tokenizer. The catcher retains both the initial hidden input and `v_first` for each example ([rwkv_7.py L25–58](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/rwkv_7.py#L25-L58)). The same dataset helper later supplies the entire evaluation list ([rwkv_7.py L409–412](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/rwkv_7.py#L409-L412)). The calibration contexts thus overlap that list even though the last word was withheld.

[rwkv_7.py L111–117](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/rwkv_7.py#L111-L117)

```python
        full = find_layers(
            layer,
            find_mul=False,
            find_conv=args.quant_conv,
        )  # args.quant_mul

        sequential = [[k for k in list(full.keys()) if "block_sparse_moe.gate" not in k]]
```

[rwkv_7.py L194–199](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/rwkv_7.py#L194-L199)

```python
        if args.quant_mul:
            full = find_layers(
                layer,
                find_mul=args.quant_mul,
                find_conv=False,
            )
```

The discovery helper starts with convolution and linear classes. Setting `find_conv=False` empties that list before adding the custom multipliers ([utils/modelutils.py L84–102](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/utils/modelutils.py#L84-L102)). Thus the first pass includes linear projections and excludes the multipliers. All its hooks run before those projections are replaced ([rwkv_7.py L139–166](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/rwkv_7.py#L139-L166)). In the second pass the multiplication hooks observe the block **after** ordinary projections have been quantized ([rwkv_7.py L206–229](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/rwkv_7.py#L206-L229), [rwkv_7.py L231–264](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/rwkv_7.py#L231-L264)). A final replay passes both outputs on to the next block ([rwkv_7.py L266–273](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/rwkv_7.py#L266-L273)).

## 2. Resolve which proxy selects a projection

**Paper.** [Eqs. 5–9, p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/xu25at/xu25at.pdf#page=4) sort the flattened weights and normalize adjacent gaps by their sum. For $n$ gaps with normalized values $g$, the coarse score is $\log n-H(g)$. If that score passes its threshold, [Eqs. 17–18, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/xu25at/xu25at.pdf#page=5) inspect a weighted sum of absolute centered moments. Scalar quantization requires both scores to be below their thresholds. A large value of either favors a learned codebook.

The example instead supplies a single cutoff of 8. The argument parser gives `coherent_type` the string `default` ([rwkv_7.py L288–292](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/rwkv_7.py#L288-L292), [rwkv_7.py L328–333](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/rwkv_7.py#L328-L333)). The launcher explicitly passes that string to `fasterquant`, overriding the function's own default ([rwkv_7.py L173–188](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/rwkv_7.py#L173-L188), [quant/gptq.py L289–305](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L289-L305)). It falls through the named alternatives to this expression.

[quant/gptq.py L385–386](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L385-L386)

```python
                else:
                    is_incoherent_number = W.abs().max() * (W.abs() ** 2).sum().mean().rsqrt() * np.sqrt(W.shape[0] * W.shape[1])
```

[quant/gptq.py L390–400](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L390-L400)

```python
                if coherent_type == "incoherent":
                    is_incoherent = not is_coherent
                else:
                    is_incoherent = is_incoherent_number > incoherent_param

                if not is_incoherent:
                    # draw_img(W.detach().cpu().numpy(), "experiment/a_imgs/incoherent", name+".png")
                    if use_vq:
                        use_vq = False
                        include_m_step = False
                        print("weight is incoherent use m_quant instead of vq_quant")
```

The ratio is $\max |W|/\sqrt{\operatorname{mean}(W^2)}$ for an ordinary matrix. The redundant mean after summation operates on a scalar. For a finite nonzero matrix, exceeding 8 retains the VQ object. Equality or a smaller value selects the scalar backup and disables the later centroid update ([quant/gptq.py L407–411](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L407-L411)). The log text at line 400 can be confusing. The state changes determine the result.

This test can distinguish two tensors whose sorted gaps are identical. For a 128-entry matrix with a single one and 127 zeros, the ratio is $\sqrt{128}$. Adding one to every weight leaves every gap unchanged but reduces the ratio to $2/\sqrt{131/128}$. The first tensor keeps the codebook and the translated tensor switches to the backup.

## 3. Check whether the alternative branch implements the manuscript

[quant/gptq.py L345–355](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L345-L355)

```python
                elif coherent_type == "hce_v2":
                    W_sort = W.contiguous().view(-1).sort()[0]
                    G = (W_sort[1:] - W_sort[:-1]).unique()
                    G_norm = G / G.sum()
                    is_incoherent_number = -(G_norm * torch.log(G_norm + 1e-12)).sum()
                elif coherent_type == "incoherent":
                    if G_norm[0] == 0:
                        G_norm = G_norm[1:]
                    n = G_norm.numel()

                    hce = -np.log(1 / n) + ((G_norm) * torch.log(G_norm)).sum()
```

The `hce_v2` branch constructs `G_norm` from **unique** gaps, which loses multiplicities. The separate `incoherent` branch reads that local variable before creating it on its own path. These alternatives cannot both execute in the same call. Even with that dependency supplied, the later comparison would require a pair of cutoffs.

[quant/gptq.py L380–384](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L380-L384)

```python
                    if all_metric_list is not None:
                        all_metric_list[0].append(hce)
                        all_metric_list[1].append(fine_number)

                    is_coherent = hce<incoherent_param[0] and fine_number<incoherent_param[1] # is_incoherent_number > incoherent_param
```

The CLI parses a single float. Changing the option name alone therefore does not establish an executable implementation of Eq. 18. The displayed moment calculations ([quant/gptq.py L357–378](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L357-L378)) show the intended distinction between global uniformity and local outliers. They are outside the documented example's active path.

## 4. Follow the projection that retains a codebook

The primary object is a configured VQ quantizer and the backup is an ordinary per-channel quantizer with MSE fitting disabled ([rwkv_7.py L60–76](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/rwkv_7.py#L60-L76), [rwkv_7.py L143–152](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/rwkv_7.py#L143-L152)). The codebook width in the command sets centroid precision. The number of centroids comes from another calculation.

[quant/vq_quant.py L390–392](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/vq_quant.py#L390-L392)

```python
    def configure(self, wbits, **_):
        self.wbits = int(wbits * self.vq_dim)
        self.n_centroids = int(2**self.wbits)
```

With dimension one there are eight learned scalar levels. These need not be evenly spaced. For a matrix, the requested group of 64 weights spans two rows by 32 columns, and the fitter advances 32 columns at a time ([quant/vq_quant.py L360–373](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/vq_quant.py#L360-L373), [quant/gptq.py L444–452](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L444-L452)). The initializer orders points by distance from the group mean using the inverse scatter matrix and selects spaced ranks ([quant/vq_quant.py L268–288](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/vq_quant.py#L268-L288)). A constant group would have a singular scatter matrix. The initializer shown here has no regularizer. The command leaves the per-iteration rounding option off, so centroid quantization follows clustering ([rwkv_7.py L368–379](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/rwkv_7.py#L368-L379), [quant/vq_quant.py L411–433](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/vq_quant.py#L411-L433)).

[quant/gptq.py L506–514](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L506-L514)

```python
                        extra_args = {}
                        if use_vq:
                            if vq_dim > 1 and hessian_weighted_lookups:
                                H_inv_diag = torch.diag(Hinv)[i1 + i : i1 + i + groupsize]
                                extra_args["H_inv_diag"] = H_inv_diag

                        W_group = W[:, (i1 + i) : (i1 + i + groupsize)]

                        W_group_scaled = W_group
```

[quant/gptq.py L631–638](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L631-L638)

```python
                    H_inv_diag = None
                    if vq_dim > 1 and hessian_weighted_lookups:
                        H_inv_diag = 1.0 / d.to(w.device)

                    q, assmt = vq_quantize(w_scaled, self.quantizer, H_inv_diag=H_inv_diag)  # R x 1 x D, R x 1
                    q = torch.mul(q, s)  # de-scaling

                    self.assignments[-1].append(assmt)
```

Both uses of the Hessian lookup option require dimension greater than one. This condition is false for the example. Calibration still matters. The projection accumulates a Gram matrix, retains a copy for reconstruction, handles dead inputs and forms the damped inverse factor ([quant/gptq.py L76–103](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L76-L103), [quant/gptq.py L425–434](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L425-L434), [quant/gptq.py L461–470](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L461-L470)). Group parameters are fitted from a slice of `W`. The current assignment reads the working copy `W1`, aliased by `W1_scaled` with scaling disabled ([quant/gptq.py L476–492](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L476-L492)). Earlier assignments can modify that copy before the next lookup. Both the scalar and codebook paths propagate errors within the block and into its suffix ([quant/gptq.py L587–605](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L587-L605), [quant/gptq.py L640–657](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L640-L657)).

[quant/gptq.py L679–680](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L679-L680)

```python
        if include_m_step:  # and not use_incoherent  [768, 64]
            Q = self.lut_m_step(Q, groupsize, self.quantizer, scale=S, svd_rank=svd_rank, logger=logger, mquantizers=mquantizers)
```

For the retained codebook the requested rank fraction 0.5 gives four components from eight centroids. The SVD acts on stacked codebooks. The optimizer rebuilds weights from saved assignments, tunes the factors against a quadratic reconstruction loss and contains restart logic if the loss worsens ([quant/gptq.py L119–158](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L119-L158), [quant/gptq.py L159–211](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L159-L211)). This stage is separate from the 100 clustering iterations. The function writes dense reconstructed weights back to the layer ([quant/gptq.py L733–735](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L733-L735)).

## 5. Inspect the activation statistic for a multiplier

For example, the time-mixing branch multiplies a shifted difference by a learned vector ([models/rwkv_v7.py L273–278](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/models/rwkv_v7.py#L273-L278), [models/rwkv_v7.py L392–399](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/models/rwkv_v7.py#L392-L399)). The wrapper records the same parameter as its weight and multiplies its two operands directly ([models/rwkv_v7.py L59–65](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/models/rwkv_v7.py#L59-L65)). [Eq. 19, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/xu25at/xu25at.pdf#page=5) weights squared coefficient errors by squared representative activations. The continuation on [p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/xu25at/xu25at.pdf#page=6) describes percentile clipping before averaging.

[quant/gptq.py L773–778](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L773-L778)

```python
        if self.mask is None:
            self.mask = torch.mean(inp, dim=[0, 1], keepdim=True).abs()
        else:
            self.mask *= self.nsamples / (self.nsamples + tmp)
            self.nsamples += tmp
            self.mask += torch.mean(inp, dim=[0, 1], keepdim=True).abs() * (tmp / self.nsamples)
```

The collector instead takes the absolute value **after** averaging over the first two axes of each input. Opposite signs can cancel. A second detail affects the running mean. The constructor initializes `nsamples` to zero ([quant/gptq.py L759–761](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L759-L761)). The first branch assigns the mask without incrementing the count. At the second positive-sized call the old mask is therefore multiplied by zero. For three equal batches with absolute means 10, 2 and 4 the result is 3, while the mean of all three is $16/3$.

[quant/gptq.py L808–813](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L808-L813)

```python
        W = self.layer.weight.data.clone()  # o i
        W = W.float()

        self.mask = self.mask * 1e3

        if False:  # use_incoherent:
```

The multiplier solver scales this statistic by 1,000. Its initial proxy branch and the later per-group alternative are guarded by literal false conditions ([quant/gptq.py L889–900](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L889-L900)). For a weight of shape $1\times1\times d$ the quantizer advances in slices of 64, with one group per slice ([quant/vq_quant.py L347–358](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/vq_quant.py#L347-L358), [quant/gptq.py L855–870](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L855-L870)). The example resets VQ, slices the mask and calls the multiplication-specific fitter ([quant/gptq.py L872–887](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L872-L887)).

## 6. Identify where that mask influences the decoded weight

[quant/vq_quant.py L253–259](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/vq_quant.py#L253-L259)

```python
    for iter in range(iters):
        # E-step
        assignments, dist = get_assignments_mul(X, centroids, chunk_size=assignment_chunk_size, mask=None)

        # M-step: gather all values for each centroid and compute means
        # Centroids is shape G x D x K; assignments is shape G x N
        kmeans_m_step_3_mul(centroids, n_centroids, assignments, X, mask=mask)
```

The assignment step receives no mask and uses ones ([quant/vq_quant.py L218–225](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/vq_quant.py#L218-L225), [quant/vq_quant.py L229–240](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/vq_quant.py#L229-L240)). At dimension one, a positive weight common to every candidate for the same point would preserve the nearest centroid anyway. Zero weights make that equivalence less direct.

[quant/vq_quant.py L195–201](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/vq_quant.py#L195-L201)

```python
    else:
        mask = mask.reshape(X.shape)
        # print("*****", assignments_expanded.shape,  mask.shape )

        score = assignments_expanded * mask
        norm = 1.0 / torch.clip(score.sum(1), min=1)
        clusters_for_centroid = torch.einsum("gnd,gnk,gk->gkd", X, score, norm)
```

For a cluster $C$ with coefficient values $u_i$ and scaled mask $m_i$, the update is $\sum_{i\in C}m_i u_i/\max(1,\sum_{i\in C}m_i)$. The lower bound on the denominator gives zero for an empty cluster and shrinks a cluster with total mass below one. This is where the difference between absolute means and squared representative activations changes the fit. The multiplication fitter then rounds the centroids ([quant/vq_quant.py L452–475](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/vq_quant.py#L452-L475)).

[quant/gptq.py L946–952](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L946-L952)

```python
            else:
                q, assmt = vq_quantize_mul(W1, self.quantizer, mask=None)

                self.assignments[-1].append(assmt)

                Q[..., i1:i2] = q
                Losses[..., i1:i2] = (W1 - q) ** 2  # R x D / 1 x D
```

The final lookup again uses no mask. The extra projection-style refinement is commented out here, and the reconstructed array replaces the original parameter ([quant/gptq.py L959–965](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/quant/gptq.py#L959-L965)). The example omits `--save`. The optional writer serializes the model object ([rwkv_7.py L321–323](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/rwkv_7.py#L321-L323), [rwkv_7.py L414–416](https://github.com/xuchen-dev/RWKVQuant/blob/1652bd047e59f22e96d91edf706a9536860f874b/rwkv_7.py#L414-L416)). The fitting code and its nominal index widths alone do not establish a packed recurrent inference format.
