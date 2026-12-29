# SparseGPT | How pruning and rounding share one error update

**Elias Frantar and Dan Alistarh.** *SparseGPT: Massive Language Models Can be Accurately Pruned in One-Shot*, ICML 2023. [Paper](https://proceedings.mlr.press/v202/frantar23a/frantar23a.pdf) · [Archived text](https://proceedings.mlr.press/v202/frantar23a/frantar23a.pdf) · [Pinned source](https://github.com/IST-DASLab/sparsegpt/tree/147d2159dc4f3e9f73e47b32c04d7b3708f44436)

SparseGPT lets different rows keep different weights while sharing one sequence of curvature calculations. At column j it freezes each entry at zero, at its current value or at a quantized value. Only the remaining columns can compensate. The joint algorithm has a useful consequence. Even a kept weight can change a later pruning decision through its rounding error.

**Source boundary.** The local snapshot is `ptq/codebases/collection/IST-DASLab/sparsegpt/147d2159dc4f3e9f73e47b32c04d7b3708f44436`, recorded at revision `147d2159dc4f3e9f73e47b32c04d7b3708f44436`. This trace follows the README's joint OPT-125M example, then checks the pruning-only and 2:4 variants where their control flow differs. The source excerpts match the snapshot. The snapshot contains no local Git history for an independent commit check.

## 1. Activate the one-pass procedure and collect block inputs

**Main body.** Section 2, Eq. (1) ([p. 2](https://proceedings.mlr.press/v202/frantar23a/frantar23a.pdf#page=2)) minimizes output reconstruction error over the sparsity pattern and remaining values. Section 4 ([p. 6](https://proceedings.mlr.press/v202/frantar23a/frantar23a.pdf#page=6)) uses sequential Transformer blocks, 128 random 2,048-token C4 spans and no fine-tuning.

[README.md, L37–L37](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/README.md#L37-L37) · commit `147d2159dc4f3e9f73e47b32c04d7b3708f44436`

```bash
python opt.py facebook/opt-125m c4 --sparsity .5 --wbits 4
```

[opt.py, L323–L325](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py#L323-L325) · commit `147d2159dc4f3e9f73e47b32c04d7b3708f44436`

```python
    if (args.sparsity or args.prunen) and not args.gmp:
        tick = time.time()
        opt_sequential(model, dataloader, DEV)
```

**Command behavior.** This driver enters the solver only when sparsity or the N in N:M is nonzero and magnitude pruning is disabled. Passing `--wbits 4` alone skips the compression pass. The `--gmp` baseline instead thresholds absolute weights during evaluation ([opt.py, L185–L196](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py#L185-L196)). The two other README examples request unstructured pruning at the original precision and 2:4 pruning respectively ([README.md, L30–L34](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/README.md#L30-L34)). Defaults select all decoder blocks and all matching module names, with 128 samples, seed zero, a damping fraction of 0.01 and a block size of 128 ([opt.py, L248–L298](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py#L248-L298)).

The driver reads the sequence length from the OPT configuration ([opt.py, L24–L27](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py#L24-L27), [opt.py, L316–L321](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py#L316-L321)). C4 calibration samples a document in the first training shard, rejects short token sequences and chooses a contiguous window ([datautils.py, L64–L85](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/datautils.py#L64-L85)). The first decoder block is temporarily replaced by a catcher that records its input and an attention mask before interrupting each forward pass ([opt.py, L33–L66](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py#L33-L66)). The search for compression targets starts inside each decoder block, excluding embeddings and the output head ([opt.py, L82–L91](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py#L82-L91), [modelutils.py, L8–L16](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/modelutils.py#L8-L16)).

## 2. Accumulate a single matrix for the output rows

**Main body.** Section 3.1, Eq. (2) and Figure 3 ([p. 3](https://proceedings.mlr.press/v202/frantar23a/frantar23a.pdf#page=3)) explain the cost of solving a different masked regression for each output row. Equations (4)–(5) and Figure 4 ([p. 4](https://proceedings.mlr.press/v202/frantar23a/frantar23a.pdf#page=4)) instead share the unprocessed suffix of input columns across all rows.

[opt.py, L102–L108](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py#L102-L108) · commit `147d2159dc4f3e9f73e47b32c04d7b3708f44436`

```python
        handles = []
        for name in gpts:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]
        for h in handles:
            h.remove()
```

[sparsegpt.py, L43–L46](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py#L43-L46) · commit `147d2159dc4f3e9f73e47b32c04d7b3708f44436`

```python
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())
```

**What the hooks measure.** Each projection has its own accumulator of shape [input width, input width] ([sparsegpt.py, L19–L30](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py#L19-L30)). A hook passes the projection input to `add_batch` ([opt.py, L98–L101](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py#L98-L101)). It records batch size before flattening tokens and transposes the resulting matrix ([sparsegpt.py, L32–L42](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py#L32-L42)). After N sequences the accumulator is (2/N) times the sum of the input outer products over all tokens. This is a sequence-normalized Hessian. At fixed length it differs from a token-normalized second moment by a global factor. All projection hooks run before any projection in this block is compressed. Earlier Transformer blocks have already been processed.

## 3. Fit the grid before touching dead columns, then factor the curvature

**Main body.** Section 3.1, Eq. (3) ([p. 3](https://proceedings.mlr.press/v202/frantar23a/frantar23a.pdf#page=3)) gives the cost and compensation for fixing one weight to zero. Algorithm 1 ([p. 5](https://proceedings.mlr.press/v202/frantar23a/frantar23a.pdf#page=5)) represents successive suffix inverses using a Cholesky factor. Section 3.5, Eq. (7) ([p. 6](https://proceedings.mlr.press/v202/frantar23a/frantar23a.pdf#page=6)) extends the target to a quantized value.

[opt.py, L92–L96](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py#L92-L96) · commit `147d2159dc4f3e9f73e47b32c04d7b3708f44436`

```python
            if args.wbits < 16:
                gpts[name].quantizer = Quantizer()
                gpts[name].quantizer.configure(
                    args.wbits, perchannel=True, sym=False, mse=False
                )
```

[sparsegpt.py, L58–L60](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py#L58-L60) · commit `147d2159dc4f3e9f73e47b32c04d7b3708f44436`

```python
        if hasattr(self, 'quantizer'):
            if not self.quantizer.ready():
                self.quantizer.find_params(W, weight=True)
```

The joint branch fits an asymmetric grid once per output row on the original FP32 copy of the full matrix. The helper flattens each row, includes zero in its range and substitutes [−1,1] for an all-zero row. At four bits the scale is the range divided by 15 and the zero point is `round(−minimum / scale)` ([quant.py, L18–L42](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/quant.py#L18-L42), [quant.py, L54–L71](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/quant.py#L54-L71), [quant.py, L99–L106](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/quant.py#L99-L106)). Grid search for a lower-error clipping range is disabled. The scale and zero point remain fixed for every later column. In particular an input feature with no calibration activity can affect these fitted extrema before its weight column is zeroed.

[sparsegpt.py, L66–L68](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py#L66-L68) · commit `147d2159dc4f3e9f73e47b32c04d7b3708f44436`

```python
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0
```

[sparsegpt.py, L72–L78](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py#L72-L78) · commit `147d2159dc4f3e9f73e47b32c04d7b3708f44436`

```python
        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp
        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H
```

**What `Hinv` stores.** Dead input coordinates get unit diagonal entries before the mean-diagonal ridge is computed. The first Cholesky factor enables inversion of the damped matrix. The second is an upper triangular R satisfying RᵀR = H⁻¹. For the suffix starting at j, the corresponding trailing triangular block represents the inverse of the remaining Hessian after elimination. Its first diagonal entry in the inverse is R[j,j]² and the first row is R[j,j] R[j,j:]. This explains both the squared denominator in scoring and the single division followed by multiplication by a row of R in the update.

## 4. Choose which entries to freeze at zero

**Main body.** Sections 3.2–3.4 ([p. 5](https://proceedings.mlr.press/v202/frantar23a/frantar23a.pdf#page=5)) distinguish the adaptive mask width Bₛ from the width B used for batched compensation. Algorithm 1's M marks **kept** weights. In the code `mask1=True` marks **pruned** weights.

[sparsegpt.py, L96–L98](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py#L96-L98) · commit `147d2159dc4f3e9f73e47b32c04d7b3708f44436`

```python
                    tmp = W1 ** 2 / (torch.diag(Hinv1).reshape((1, -1))) ** 2
                    thresh = torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)]
                    mask1 = tmp <= thresh
```

The driver passes one `blocksize` into `fasterprune` ([opt.py, L110–L117](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py#L110-L117)). For unstructured pruning it sets both widths. Each iteration clones the next up-to-128 columns **after** earlier blocks have updated them ([sparsegpt.py, L80–L95](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py#L80-L95)). The selection pool includes all output rows and all columns in that block. A sensitive input column can therefore keep more weights than its neighbors. Once chosen, the mask is fixed until the next block, even though compensation keeps changing the values inside it.

**Threshold check.** With eight distinct scores and sparsity 0.5, the sorted zero-based index is 4, the fifth smallest score. The inclusive comparison masks five entries. More generally the rule masks at least floor(p × count) + 1 entries at valid indices, with ties potentially increasing that count. This is slightly different from Algorithm 1's exact fraction. The entry point also attempts an out-of-range sorted index if given 1.0 for unstructured sparsity.

[sparsegpt.py, L106–L108](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py#L106-L108) · commit `147d2159dc4f3e9f73e47b32c04d7b3708f44436`

```python
                if prunen != 0 and i % prunem == 0:
                    tmp = W1[:, i:(i + prunem)] ** 2 / (torch.diag(Hinv1)[i:(i + prunem)].reshape((1, -1))) ** 2
                    mask1.scatter_(1, i + torch.topk(tmp, prunen, dim=1, largest=False)[1], True)
```

**2:4 variant.** N:M mode initializes an empty mask ([sparsegpt.py, L99–L104](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py#L99-L104)). Every four columns the 2:4 command looks at the current four scores **per row** and marks the smallest two by index. Earlier columns in the outer block can affect that decision. This makes the effective mask width four while retaining a 128-column batched update. Group counting restarts at every outer block, so custom block widths should align with M and the input width should provide complete groups. The rule selects two indices, and other retained weights may already be zero or may later round to zero.

## 5. Freeze the target, propagate one residual and carry it across blocks

**Main body.** Equation (6) ([p. 5](https://proceedings.mlr.press/v202/frantar23a/frantar23a.pdf#page=5)) freezes a retained entry at its present value in pruning-only mode. Equation (7) ([p. 6](https://proceedings.mlr.press/v202/frantar23a/frantar23a.pdf#page=6)) changes the numerator to the current weight minus the masked quantized target. The residual is normalized by the factor diagonal.

[sparsegpt.py, L110–L116](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py#L110-L116) · commit `147d2159dc4f3e9f73e47b32c04d7b3708f44436`

```python
                q = w.clone()
                q[mask1[:, i]] = 0

                if hasattr(self, 'quantizer'):
                    q = quantize(
                        q.unsqueeze(1), self.quantizer.scale, self.quantizer.zero, self.quantizer.maxq
                    ).flatten()
```

[quant.py, L6–L8](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/quant.py#L6-L8) · commit `147d2159dc4f3e9f73e47b32c04d7b3708f44436`

```python
def quantize(x, scale, zero, maxq):
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return scale * (q - zero)
```

The implementation zeroes masked positions before quantizing the column. For this grid, numeric zero encodes to the integer zero point and decodes to zero. The order therefore gives the same target as masking after quantization in Eq. (7). In the pruning-only example a kept entry has zero residual. With four-bit rounding a kept entry can generate a nonzero residual. At either precision the pruned entries stay zero.

[sparsegpt.py, L121–L123](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py#L121-L123) · commit `147d2159dc4f3e9f73e47b32c04d7b3708f44436`

```python
                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1
```

[sparsegpt.py, L125–L128](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py#L125-L128) · commit `147d2159dc4f3e9f73e47b32c04d7b3708f44436`

```python
            W[:, i1:i2] = Q1
            Losses += torch.sum(Losses1, 1) / 2

            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
```

**One row by hand.** Suppose the current weight is 0.7 and the factor row starts [2, 0.4]. Pruning gives a normalized residual of 0.35 and subtracts 0.14 from the next weight. Keeping it on a grid that rounds to 0.6 gives a normalized residual of 0.05 and subtracts only 0.02. Keeping it without quantization leaves the next weight untouched. At the current coordinate the subtraction is always exactly the residual times 2 in this example, landing on the chosen target.

The implementation records targets in `Q1`, sums half the squared normalized errors for its diagnostic, and updates later blocks together using `Err1` ([sparsegpt.py, L118–L128](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py#L118-L128), [sparsegpt.py, L136–L138](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py#L136-L138)). Writing the stored targets back locks the completed block. No earlier column is revisited. A later **block's** unstructured mask can respond to earlier rounding, while the current block's existing mask cannot.

## 6. Recompute the next block's inputs and inspect what survives saving

**Main body.** Section 4 ([p. 6](https://proceedings.mlr.press/v202/frantar23a/frantar23a.pdf#page=6)) specifies full-stride perplexity. Section 4.1 ([p. 7](https://proceedings.mlr.press/v202/frantar23a/frantar23a.pdf#page=7)) and Figure 6 ([p. 8](https://proceedings.mlr.press/v202/frantar23a/frantar23a.pdf#page=8)) compare joint 50% pruning and four-bit quantization to three-bit dense storage under a particular encoding.

[sparsegpt.py, L140–L142](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py#L140-L142) · commit `147d2159dc4f3e9f73e47b32c04d7b3708f44436`

```python
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.layer.weight.data = W.reshape(self.layer.weight.shape).to(self.layer.weight.data.dtype)
```

[opt.py, L119–L126](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py#L119-L126) · commit `147d2159dc4f3e9f73e47b32c04d7b3708f44436`

```python
        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]

        layers[i] = layer.cpu()
        del layer
        torch.cuda.empty_cache()

        inps, outs = outs, inps
```

After each matrix the driver releases its curvature buffers ([sparsegpt.py, L146–L151](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py#L146-L151), [opt.py, L110–L117](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py#L110-L117)). After the full decoder block it replays the calibration inputs and swaps the input and output buffers. This is the point where compressed activations reach the next block. The immediate zero-count diagnostic stops after encountering a parameter whose name contains `fc2` ([opt.py, L326–L330](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py#L326-L330)). Its printout is only a prefix of the model.

**Evaluation and storage.** The driver evaluates raw WikiText2, PTB and C4, then optionally calls `save_pretrained` ([opt.py, L332–L340](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py#L332-L340)). C4 validation joins the first 1,100 documents and caps their token count at 256 windows ([datautils.py, L87–L95](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/datautils.py#L87-L95)). The evaluator keeps complete nonoverlapping windows and exponentiates the mean shifted cross-entropy ([opt.py, L134–L139](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py#L134-L139), [opt.py, L164–L171](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py#L164-L171), [opt.py, L209–L227](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py#L209-L227)).

The paper's ideal payload is one mask bit plus 0.5 × 4 value bits per original weight, before scale metadata. The code above instead writes the reconstructed matrix in the original dtype and leaves the ordinary model layers in place. No packed mask, four-bit value stream or sparse inference operator is installed on this path. The saved checkpoint preserves the numerical effect of the compression. Its file size and dense execution time cannot verify the ideal payload or speedup.

**Verification limits.** The comparison uses static source inspection and independent arithmetic. No downloaded project code, calibration run, checkpoint load, perplexity evaluation or hardware benchmark was executed.
