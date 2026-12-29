# 224 · Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning

[NeurIPS 2022 manuscript](https://proceedings.neurips.cc/paper_files/paper/2022/file/1caf09c9f4e6b0150b06a07e77f2710c-Paper-Conference.pdf) · [Local manuscript text](https://proceedings.neurips.cc/paper_files/paper/2022/file/1caf09c9f4e6b0150b06a07e77f2710c-Paper-Conference.pdf) · [IST-DASLab/OBC at `9b7979bfc9ee20d87db553823a32ee9890beaa99`](https://github.com/IST-DASLab/OBC/tree/9b7979bfc9ee20d87db553823a32ee9890beaa99)

## A row can change after each decision

[Section 3, Eqs. 1–3, p. 4](https://proceedings.neurips.cc/paper_files/paper/2022/file/1caf09c9f4e6b0150b06a07e77f2710c-Paper-Conference.pdf#page=4) turns compression into a sequence of small constrained problems. For calibration columns $X$ and a reference matrix $W$, the layer objective is $\|WX-\widehat WX\|_F^2$. Its Hessian is block diagonal across output rows. Within each row the curvature is proportional to $2XX^\top$. Fixing one coordinate changes the best values for other coordinates in that row, even when the quantization grid stays fixed.

The release supports both pruning and quantization. The first two example commands at [README.md L29–36](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/README.md#L29-L36) select different constraints. A third command loads a pruned state before quantizing it ([README.md L46–47](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/README.md#L46-L47)).

[README.md L32–36](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/README.md#L32-L36)

```bash
# Quantize weights and activations
python main_trueobs.py rn18 imagenet quant --wbits 4 --abits 4 --save rn18_4w4a.pth

# Prune to the N:M pattern
python main_trueobs.py rn18 imagenet nmprune --prunen 2 --prunem 4 --save rn18_24.pth
```

The first command selects the ResNet-18 ImageNet path. Both widths are below the default of 32, so the driver enables weight compression and inserts activation wrappers ([main_trueobs.py L32–39](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/main_trueobs.py#L32-L39), [main_trueobs.py L63–73](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/main_trueobs.py#L63-L73)). The destination is `modelp`. The model called `modeld` is constructed separately and supplies calibration activations. The optional sparse checkpoint is loaded into the destination only.

## What supplies the curvature

The driver requests 1,024 examples and defaults to ten rounds for this model with augmentation enabled ([main_trueobs.py L23–30](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/main_trueobs.py#L23-L30), [main_trueobs.py L51–60](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/main_trueobs.py#L51-L60)). ImageNet uses a random subset with random resized crops and horizontal flips ([datautils.py L17–21](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/datautils.py#L17-L21), [datautils.py L27–40](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/datautils.py#L27-L40), [datautils.py L104–108](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/datautils.py#L104-L108)). These are repeated views of the calibration subset, as in [§6, p. 8](https://proceedings.neurips.cc/paper_files/paper/2022/file/1caf09c9f4e6b0150b06a07e77f2710c-Paper-Conference.pdf#page=8).

[main_trueobs.py L115–124](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/main_trueobs.py#L115-L124)

```python
    handles = []
    for name in trueobs:
        handles.append(layersd[name].register_forward_hook(add_batch(name)))
    for i in range(args.nrounds):
        for j, batch in enumerate(dataloader):
            print(i, j)
            with torch.no_grad():
                run(modeld, batch)
    for h in handles:
        h.remove()
```

Every target sees the reference pass before the driver compresses any of the destination layers. The hook at [main_trueobs.py L111–114](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/main_trueobs.py#L111-L114) passes both input and output. Apart from debugging, the accumulated statistic depends on the input. A linear layer uses columns of features. A convolution uses unfolded patches with its own kernel size, dilation, padding and stride ([trueobs.py L31–49](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/trueobs.py#L31-L49)).

[trueobs.py L50–52](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/trueobs.py#L50-L52)

```python
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        self.H += 2 / self.nsamples * (inp.matmul(inp.t())).double()
```

The counter increments by the incoming batch size measured before flattening. The matrix product includes all patch or token columns. After multiple calls the statistic equals twice the sum of the batch Gram matrices divided by the accumulated example count. A common positive multiplier scales predicted costs but cancels in a compensation ratio. The normalization matters when comparing reported losses between layers.

The implementation flattens convolution filters, casts the accumulated matrix to float and optionally adds damping proportional to the mean diagonal ([trueobs.py L70–83](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/trueobs.py#L70-L83)). The launcher's relative damping defaults to zero. Unobserved directions receive a unit diagonal and zero weights. A separate fallback at [trueobs.py L54–61](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/trueobs.py#L54-L61) retries failed Cholesky inversion after adding an identity matrix. This fallback has an absolute scale.

## Fit the grid once

[main_trueobs.py L99–107](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/main_trueobs.py#L99-L107)

```python
    if aquant:
        layersp[name].quantizer.configure(
            args.abits, sym=args.asym, mse=not args.aminmax
        )
    if wquant:
        trueobs[name].quantizer = Quantizer()
        trueobs[name].quantizer.configure(
            args.wbits, perchannel=not args.wperweight, sym=not args.wasym, mse=not args.wminmax
        )
```

The two symmetry expressions use opposite Boolean conventions. With the command as printed, weight quantization is symmetric per output channel and activation quantization is asymmetric. Both request a search. The variable `mse` selects a grid search whose default exponent is 2.4 ([quant.py L17–26](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/quant.py#L17-L26)). It includes zero in the initial range and gives an all-zero interval a nonzero replacement ([quant.py L49–66](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/quant.py#L49-L66)).

[quant.py L70–80](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/quant.py#L70-L80)

```python
            for i in range(int(self.maxshrink * self.grid)):
                p = 1 - i / self.grid 
                xmin1 = p * xmin
                xmax1 = p * xmax
                scale1 = (xmax1 - xmin1) / self.maxq
                zero1 = torch.round(-xmin1 / scale1) if not self.sym else self.zero
                q = quantize(x, scale1.unsqueeze(1), zero1.unsqueeze(1), self.maxq)
                q -= x
                q.abs_()
                q.pow_(self.norm)
                err = torch.sum(q, 1)
```

The search evaluates 80 shrink factors from 1.00 through 0.21 for the default settings. The clipping criterion is separate from the quadratic calibration objective used to order weights. The reconstruction function returns a real value on the selected grid.

[quant.py L5–7](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/quant.py#L5-L7)

```python
def quantize(x, scale, zero, maxq):
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return scale * (q - zero)
```

With four bits and symmetric mode the code offset is eight and the possible decoded values run from $-8\Delta$ to $7\Delta$. A fixed offset of eight gives a representable zero. The grid is fitted before the loop over row batches.

[trueobs.py L111–119](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/trueobs.py#L111-L119)

```python
    def quantize(self, parallel=32):
        W, H, Hinv1, Losses = self.prepare()

        Q = torch.zeros_like(W)
        self.quantizer.find_params(W, weight=True)

        for i1 in range(0, self.rows, parallel):
            i2, count, w, Hinv, mask, rangecount, idxcount = self.prepare_iter(i1, parallel, W, Hinv1)
            start = self.prepare_sparse(w, mask, Hinv, H)
```

Each batch gets an independent inverse copy per row ([trueobs.py L89–97](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/trueobs.py#L89-L97)). For a previously pruned weight matrix the helper disconnects every existing zero from its row's curvature, inserts unit diagonals at those locations and inverts again.

[trueobs.py L99–109](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/trueobs.py#L99-L109)

```python
    def prepare_sparse(self, w, mask, Hinv, H): 
        start = int(torch.min(torch.sum((w == 0).float(), 1)).item()) + 1
        for i in range(w.shape[0]):
            tmp = w[i] == 0
            H1 = H.clone()
            H1[tmp, :] = 0
            H1[:, tmp] = 0
            H1[tmp, tmp] = 1
            Hinv[i] = self.invert(H1)
            mask[i, torch.nonzero(tmp, as_tuple=True)[0][:(start - 1)]] = True
        return start
```

The starting index uses the **minimum** number of existing zeros across this batch of rows. That many zeros per row are marked fixed immediately. Extra zeros in a sparser row remain isolated, with zero rounding cost and no coupling to other weights. They can be selected in the ordinary loop. That explains why a single loop bound works with unequal sparsity counts.

## Which coordinate gets rounded first?

[Section 5, Eqs. 6–7, p. 7](https://proceedings.neurips.cc/paper_files/paper/2022/file/1caf09c9f4e6b0150b06a07e77f2710c-Paper-Conference.pdf#page=7) replaces the pruning displacement by the difference between a current weight and its proposed grid value. With $C$ the current inverse curvature, the ranking score is $(w_j-q_j)^2/C_{jj}$. The paper also prioritizes outliers whose displacement exceeds half a grid step. The release stores the squared threshold $\Delta^2/4$ at [trueobs.py L121–123](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/trueobs.py#L121-L123).

[trueobs.py L127–138](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/trueobs.py#L127-L138)

```python
            for quant in range(start, self.columns + 1):
                q = quantize(w, scale, zero, self.quantizer.maxq)
                err = (w - q) ** 2
                diag = torch.diagonal(Hinv, dim1=1, dim2=2)
                scores = err / diag
                scores[mask] = float('inf')
                err[mask] = 0
                j = torch.argmin(scores, 1)
                sel = torch.any(err > outlier, 1)
                sel &= w[rangecount, j] != 0
                if torch.any(sel):
                    j[sel] = torch.argmax(err[sel, :], 1)
```

The unmasked minimum gives the ordinary choice. If any residual exceeds the threshold, the override selects the largest *raw squared residual* in the row. It is suppressed when the ordinary winner is exactly zero. The strict inequality also means that an exact half-step tie alone does not activate this override. Fixed entries have infinite ranking score and zero residual for these two reductions.

For example, with a unit grid ending at seven and identity curvature, the row $(0.1,8)$ gives squared errors 0.01 and one. The ordinary rule chooses the first coordinate. The override chooses the second. Replacing 0.1 by a still-unmasked zero disables the override for that iteration. This distinction survives even if the quantizer and all other weights are identical.

[trueobs.py L139–150](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/trueobs.py#L139-L150)

```python
                Losses[i1:i2, quant] = scores[rangecount, j]
                q1 = q[rangecount, j]
                Q[idxcount, j] = q1
                row = Hinv[rangecount, j, :]
                d = diag[rangecount, j]
                w -= row * ((w[rangecount, j] - q1) / d).unsqueeze(1)
                mask[rangecount, j] = True
                if quant == self.columns:
                    break
                row /= torch.sqrt(d).unsqueeze(1)
                Hinv -= torch.bmm(row.unsqueeze(2), row.unsqueeze(1))
            Losses[i1:i2, :] /= 2
```

The chosen value is saved in a separate result matrix. For signed residual $e=w_j-q_j$, the update subtracts $eC_{j,:}/C_{jj}$ from the current row. The chosen coordinate therefore moves exactly to its assigned level in exact arithmetic. Normalizing the inverse row by the square root of its diagonal and subtracting its outer product implements the elimination in [Eq. 4 and Algorithm 1, p. 5](https://proceedings.neurips.cc/paper_files/paper/2022/file/1caf09c9f4e6b0150b06a07e77f2710c-Paper-Conference.pdf#page=5). The mask excludes that coordinate on later iterations. The factor of one half on accumulated scores matches the quadratic Taylor cost.

As a concrete example, let the inverse have unit diagonal and off-diagonal 0.5. With unit spacing, $(0.2,0.55)$ initially rounds to $(0,1)$. Fixing the first value subtracts 0.1 from the second, which then rounds to zero. The first assignment affects the next code without changing the original grid. The completed matrix replaces the layer weight at [trueobs.py L155–156](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/trueobs.py#L155-L156).

## How the pruning constraints differ

For a pruning target $q_j=0$, the same score reduces to $w_j^2/C_{jj}$. [Section 4, p. 6](https://proceedings.neurips.cc/paper_files/paper/2022/file/1caf09c9f4e6b0150b06a07e77f2710c-Paper-Conference.pdf#page=6) adapts this update to structured groups. The N:M routine first permutes convolution columns to put the channels together ([trueobs.py L63–69](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/trueobs.py#L63-L69), [trueobs.py L160–164](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/trueobs.py#L160-L164)).

[trueobs.py L170–176](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/trueobs.py#L170-L176)

```python
            for zeros in range(1, self.columns + 1):
                diag = torch.diagonal(Hinv, dim1=1, dim2=2)
                scores = w ** 2 / diag 
                tmp = (buckets >= n).repeat((1, 1, m)).flatten(1)
                scores[mask | tmp] = float('inf')
                j = torch.argmin(scores, 1)
                Losses[i1:i2, zeros] = scores[rangecount, j]
```

The bucket counts removals. Reaching $n$ excludes the whole group from further selection. The procedure stops after $n/m$ of the row has been removed, zeros the chosen entries and restores the permutation ([trueobs.py L177–195](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/trueobs.py#L177-L195)). For the example two entries are removed per four. The dispatcher checks divisibility by the group size at [main_trueobs.py L130–133](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/main_trueobs.py#L130-L133).

For unstructured pruning the release keeps successive compensated rows in a CPU trace ([trueobs.py L199–232](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/trueobs.py#L199-L232)). Block pruning replaces scalar division by the inverse of a small curvature submatrix and updates several coordinates together ([trueobs.py L265–300](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/trueobs.py#L265-L300)), corresponding to [Eq. 5, p. 6](https://proceedings.neurips.cc/paper_files/paper/2022/file/1caf09c9f4e6b0150b06a07e77f2710c-Paper-Conference.pdf#page=6). Both routes use the same final allocator ([trueobs.py L237–238](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/trueobs.py#L237-L238)). It sorts recorded marginal losses across rows ([trueobs.py L305–310](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/trueobs.py#L305-L310)).

[trueobs.py L315–321](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/trueobs.py#L315-L321)

```python
            for j, sparsity in enumerate(sparsities):
                count = int(math.ceil(self.rows * blockcount * sparsity))
                perrow = torch.sum(
                    torch.div(order[:count], blockcount, rounding_mode='trunc') == i
                ).item()
                losses[j] += torch.sum(self.Losses[i, :(perrow + 1)]).item()
                Ws[j][i, :] = Trace[perrow, i % parallel, :]
```

The ranking supplies a **count** per row. The restored row is the prefix of its own trace at that count. It never assembles a row by independently copying entries from arbitrary trace positions. If marginal losses within a row decrease, a later loss can enter the global ranking before an earlier one. In that case the counted prefix and the individually selected events differ. The accumulated loss uses the restored prefix.

## What reaches the saved file

The activation calibration in the first command happens after the weight updates, but its hooks still attach to the reference model.

[main_trueobs.py L168–178](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/main_trueobs.py#L168-L178)

```python
    def init_actquant(name):
        def tmp(layer, inp, out):
            layersp[name].quantizer.find_params(inp[0].data)
        return tmp
    handles = []
    for name in layersd:
        handles.append(layersd[name].register_forward_hook(init_actquant(name)))
    with torch.no_grad():
        run(modeld, next(iter(dataloader)))
    for h in handles:
        h.remove()
```

The driver uses one batch from a fresh iterator for those ranges. During inference the wrapper quantizes the input before the stored module runs ([quant.py L134–137](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/quant.py#L134-L137)). The save call at [main_trueobs.py L180–181](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/main_trueobs.py#L180-L181) writes the destination state dictionary. It contains reconstructed weights and activation quantizer state. There is no packed four-bit tensor export in this command.

[Section 6, p. 8](https://proceedings.neurips.cc/paper_files/paper/2022/file/1caf09c9f4e6b0150b06a07e77f2710c-Paper-Conference.pdf#page=8) also describes nonuniform budgets and postprocessing. These require separate entry points. The database route selects the unaugmented loader for loss scoring ([database.py L210–220](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/database.py#L210-L220)), and the dynamic program compares the previous layer's feasible costs plus the cost of a proposed choice, then backtracks through recorded decisions ([spdy.py L166–185](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/spdy.py#L166-L185)). The stitch routine maps those indices back to stored layer variants ([spdy.py L190–206](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/spdy.py#L190-L206), [database.py L71–84](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/database.py#L71-L84)). Batch-normalization tuning resets the running statistics and replays data in training mode without gradients ([postproc.py L97–116](https://github.com/IST-DASLab/OBC/blob/9b7979bfc9ee20d87db553823a32ee9890beaa99/postproc.py#L97-L116)). Those operations must be distinguished from the single uniform compression and save above.
