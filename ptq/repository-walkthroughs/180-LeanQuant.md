# LeanQuant | Which diagonal shapes the grid, and what gets packed?

**Tianyi Zhang and Anshumali Shrivastava.** *LeanQuant: Accurate and Scalable Large Language Model Quantization with Loss-error-aware Grid*, ICLR 2025. [Paper](https://openreview.net/pdf?id=ISqx8giekS) · [Archived text](https://openreview.net/pdf?id=ISqx8giekS) · [Pinned source](https://github.com/LeanModels/LeanQuant/tree/bc8c8ee62044a0df75ae7f85a7434b379f90e31c)

LeanQuant learns the values that a weight can take before it begins rounding columns. The Llama release uses one codebook per output row. A curvature statistic determines how strongly each input coordinate affects the fit. Once a row's codebook is fixed, the weight that selects a code can still change as earlier columns are quantized. The saved indices therefore record a sequence of decisions that clustering alone would miss.

**Source boundary.** The checkout is `ptq/codebases/git-clones/LeanModels/LeanQuant/HEAD` at commit `bc8c8ee62044a0df75ae7f85a7434b379f90e31c`. This trace follows the four-bit Llama-3.1-8B-Instruct example through non-uniform grid learning, the saved state, reload and inference. It checks the affine fallback separately because the two grid families in Section 3.2 require different optimizers.

## 1. Reconstruct the calibration inputs

**Main body.** Section 4 ([p. 7](https://openreview.net/pdf?id=ISqx8giekS#page=7)) specifies 128 C4 sequences of length 2,048 and exponent `p = 4`. The release makes two ordering choices explicit and sets dampening to 10% of the mean diagonal.

[README.md, L204–L211](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/README.md#L204-L211) · commit `bc8c8ee62044a0df75ae7f85a7434b379f90e31c`

```bash
python llama.py meta-llama/Llama-3.1-8B-Instruct c4-new \
    --new-eval \
    --wbits 4 \
    --nsamples 128 \
    --true-sequential --act-order \
    --percdamp 0.1 \
    --exponent 4 \
    --save_path Llama-3.1-8B-Instruct-4bit.safetensors
```

The driver sets sequence length 2,048, loads the pretrained dtype and runs the sequential routine when precision is below 16 and nearest-only evaluation is off ([llama.py, L16–L25](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/llama.py#L16-L25), [llama.py, L323–L343](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/llama.py#L323-L343)). The defaults include sampling seed zero, full-row groups, update blocks of 128 columns and a separate k-means seed of zero ([llama.py, L257–L280](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/llama.py#L257-L280), [llama.py, L301–L318](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/llama.py#L301-L318)).

The `c4-new` loader draws documents from the first English training shard with a seeded Python generator ([datautils.py, L201–L215](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/datautils.py#L201-L215), [datautils.py, L124–L140](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/datautils.py#L124-L140)). The acceptance condition and starting-index draw disagree at one boundary.

[datautils.py, L141–L147](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/datautils.py#L141-L147) · commit `bc8c8ee62044a0df75ae7f85a7434b379f90e31c`

```python
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
            if trainenc.input_ids.shape[1] >= seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
```

A document with exactly 2,048 tokens passes the test and yields `randint(0, -1)`. For longer documents the last valid starting position is excluded. These are properties of the bounds. Whether the sampled data reaches the failing case remains unknown.

The driver disables the key/value cache and puts the embedding and first block on the primary GPU. An intercepting module records the input to block zero, then raises `ValueError` to stop that forward. Only the last attention mask and position IDs are cached for reuse ([modelutils.py, L5–L16](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/modelutils.py#L5-L16), [llama.py, L31–L72](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/llama.py#L31-L72)). The loop catches any `ValueError` without checking that the intercept ran, so a failed forward of the same exception type could also leave an unfilled input slot.

## 2. Determine which model supplies the Hessian

**Main body.** Equation (1) ([p. 4](https://openreview.net/pdf?id=ISqx8giekS#page=4)) fits layer outputs under squared error. Equations (2)–(3) use `H = 2XXᵀ` for the per-row quadratic problem. The command determines the actual `X` by replaying each decoder block in four stages.

[llama.py, L81–L87](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/llama.py#L81-L87) · commit `bc8c8ee62044a0df75ae7f85a7434b379f90e31c`

```python
        if args.true_sequential:
            sequential = [
                ['self_attn.k_proj', 'self_attn.v_proj', 'self_attn.q_proj'],
                ['self_attn.o_proj'],
                ['mlp.up_proj', 'mlp.gate_proj'],
                ['mlp.down_proj']
            ]
```

Hooks collect the inputs to all members of one stage in a common pass. The driver removes the hooks and quantizes that subset before collecting the next one ([llama.py, L91–L123](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/llama.py#L91-L123)). Thus the attention output projection sees altered queries, keys and values. The down projection sees altered up and gate projections. Each completed decoder block runs once more over all samples and supplies the input buffer for the next block ([llama.py, L125–L135](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/llama.py#L125-L135)).

[lean_quantizer.py, L73–L78](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/lean_quantizer.py#L73-L78) · commit `bc8c8ee62044a0df75ae7f85a7434b379f90e31c`

```python
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        # inp = inp.float()
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        # self.H += 2 / self.nsamples * inp.matmul(inp.t())
        self.H += inp.matmul(inp.t())
```

For a linear layer the code counts sequences before flattening tokens and transposing the activation matrix ([lean_quantizer.py, L52–L62](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/lean_quantizer.py#L52-L62)). After `N` sequences this recurrence gives `(2/N) Σ XᵢXᵢᵀ`. The averaging introduces a common scalar relative to Algorithm 1. Without special treatment of zero diagonals, rescaling both the Hessian and its proportional damping by a common factor would multiply all the clustering weights by the same constant.

## 3. Disambiguate the inverse and its triangular factor

**Main body.** Section 3.1, Eq. (4) ([p. 5](https://openreview.net/pdf?id=ISqx8giekS#page=5)) makes the penalty for fixed rounding error larger at small inverse-Hessian diagonals. Equation (5) ([p. 6](https://openreview.net/pdf?id=ISqx8giekS#page=6)) raises those entries to the power `−p`. Algorithm 1 ([p. 7](https://openreview.net/pdf?id=ISqx8giekS#page=7)) reuses the symbol for the inverse after assigning a Cholesky factor to it. The distinction changes the clustering weights.

The release sets a zero Hessian diagonal to one and zeros its weight column. With activation ordering enabled, it sorts by descending Hessian diagonal and permutes both axes of the matrix and the columns of the weights ([lean_quantizer.py, L95–L100](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/lean_quantizer.py#L95-L100), [lean_quantizer.py, L109–L118](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/lean_quantizer.py#L109-L118)).

[lean_quantizer.py, L120–L126](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/lean_quantizer.py#L120-L126) · commit `bc8c8ee62044a0df75ae7f85a7434b379f90e31c`

```python
        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=H.device)
        H[diag, diag] += damp

        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
```

Call the permuted, damped matrix `A`. After the last line, the stored object is the upper triangular `U` satisfying `UᵀU = A⁻¹`. The next alias `Hinv` refers to that object ([lean_quantizer.py, L128–L135](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/lean_quantizer.py#L128-L135)).

[lean_quantizer.py, L137–L144](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/lean_quantizer.py#L137-L144) · commit `bc8c8ee62044a0df75ae7f85a7434b379f90e31c`

```python
        if isinstance(args.exponent, float):
            kmeans_tasks = []
            W_np = W.cpu().numpy()
            Hinv_diagonal_np = (torch.diagonal(Hinv) ** (-args.exponent)).cpu().numpy()
            for j in range(W_np.shape[0]):
                kmeans_tasks.append((W_np[j, :, None], Hinv_diagonal_np, 2 ** args.wbits, args.kmeans_seed))
            kmeans_results = list(tqdm(pool.imap(kmeans_fit, kmeans_tasks), total=len(kmeans_tasks)))
            centroids = torch.from_numpy(np.stack(kmeans_results)).reshape(W.shape[0], 2 ** args.wbits).to(W.device)
```

The implementation follows the sequence of Algorithm 1. Its sample weight for column `j` is `Uⱼⱼ⁻ᵖ`. Reading Eq. (5) against the full inverse would instead use `(Σᵢ Uᵢⱼ²)⁻ᵖ`. Even for a diagonal inverse with entries 1 and 4, the factor has diagonal 1 and 2. At `p = 4` these give relative weights 16 to 1 in code and 256 to 1 under the full-inverse reading. For correlated inputs, the triangular factor also depends on the chosen order.

For very wide projections, the threshold moves the already accumulated matrix to `cuda:1` for processing and returns the factor to the original device ([lean_quantizer.py, L38–L49](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/lean_quantizer.py#L38-L49), [lean_quantizer.py, L109–L118](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/lean_quantizer.py#L109-L118), [lean_quantizer.py, L128–L129](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/lean_quantizer.py#L128-L129)). This splits the work after accumulation. The 405B example uses 64 samples and a threshold of 53,248 ([README.md, L214–L227](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/README.md#L214-L227)), a different calibration count from the general Section 4 recipe.

## 4. Fit one grid per row and check the affine alternative

**Main body.** Section 3.2.1, Eqs. (5)–(6) ([p. 6](https://openreview.net/pdf?id=ISqx8giekS#page=6)) uses weighted k-means with uniformly spaced initial centers. Section 4.3 ([p. 10](https://openreview.net/pdf?id=ISqx8giekS#page=10)) emphasizes initialization at two and three bits.

[lean_quantizer.py, L24–L31](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/lean_quantizer.py#L24-L31) · commit `bc8c8ee62044a0df75ae7f85a7434b379f90e31c`

```python
    kmeans = KMeans(
        n_clusters=n_cluster,
        init=np.linspace(weights_np.min(), weights_np.max(), num=n_cluster)[:, None] if n_cluster <= 8 else 'k-means++',
        n_init='auto',
        random_state=random_seed,
        max_iter=100,
        tol=1e-6,
    ).fit(weights_np, sample_weight=sample_weight)
```

The per-row jobs run in a CPU process pool sized from the process's available CPUs ([lean_quantizer.py, L22–L34](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/lean_quantizer.py#L22-L34)). Each job receives the same vector of column importance values and its own row of scalar weights. For four or eight centers, the initialization spans that row's minimum and maximum as in Eq. (6). The four-bit example has **16 centers**, so it uses k-means++ instead. The fit returns centers only. The eventual code for a weight is determined later.

For affine grids, Section 3.2.2, Eq. (7) ([p. 6](https://openreview.net/pdf?id=ISqx8giekS#page=6)) independently adjusts the two ends of a range, scores candidate scale and zero-point pairs with curvature weights and sets the partition count to 2,048. The fused search kernel continues on [p. 7](https://openreview.net/pdf?id=ISqx8giekS#page=7). The command-line exponent defaults to `None` and the driver always creates a separate affine quantizer ([llama.py, L304–L312](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/llama.py#L304-L312)).

[llama.py, L96–L100](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/llama.py#L96-L100) · commit `bc8c8ee62044a0df75ae7f85a7434b379f90e31c`

```python
                leanquant[name] = LeanQuant(subset[name])
                leanquant[name].quantizer = Quantizer()
                leanquant[name].quantizer.configure(
                    args.wbits, perchannel=True, sym=args.sym, mse=False
                )
```

Without a floating exponent, the code sets `centroids = None` and calls the scale/zero-point quantizer ([lean_quantizer.py, L137–L146](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/lean_quantizer.py#L137-L146), [lean_quantizer.py, L172–L180](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/lean_quantizer.py#L172-L180)). Its parameters use the row extrema extended to include zero ([quant.py, L36–L43](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/quant.py#L36-L43), [quant.py, L55–L76](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/quant.py#L55-L76)). The optional shrinkage search is disabled by `mse=False` and would score ordinary powered errors with one shared shrinkage factor anyway ([quant.py, L78–L95](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/quant.py#L78-L95)). This fallback does not establish the Eq. (7) optimizer or the Table 5 affine grid-learning speedup ([p. 10](https://openreview.net/pdf?id=ISqx8giekS#page=10)).

## 5. Choose codes after error compensation

**Main body.** Algorithm 1, steps 10–21 ([p. 7](https://openreview.net/pdf?id=ISqx8giekS#page=7)), delays the update of later blocks until the current block is complete. The code clones a block, stores its local triangular slice and reads the current column from the mutable block ([lean_quantizer.py, L148–L160](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/lean_quantizer.py#L148-L160)).

[lean_quantizer.py, L172–L175](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/lean_quantizer.py#L172-L175) · commit `bc8c8ee62044a0df75ae7f85a7434b379f90e31c`

```python
                if isinstance(centroids, torch.Tensor):
                    codes = torch.argmin((centroids - w[:, None]).abs(), dim=1, keepdim=True)
                    Q_codes[:, i1+i] = codes.flatten().to(torch.uint8).cpu()
                    q = torch.gather(centroids, 1, codes).flatten()
```

The nearest center minimizes absolute distance for each row. Within a column, multiplying squared distance by a positive importance weight would leave this choice unchanged. The curvature weighting has already changed where the centers lie. Copying the selected codes to CPU at every column also creates a transfer inside the loop.

[lean_quantizer.py, L180–L185](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/lean_quantizer.py#L180-L185) · commit `bc8c8ee62044a0df75ae7f85a7434b379f90e31c`

```python
                Q1[:, i] = q
                Losses1[:, i] = (w - q) ** 2 / d ** 2

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1
```

[lean_quantizer.py, L187–L190](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/lean_quantizer.py#L187-L190) · commit `bc8c8ee62044a0df75ae7f85a7434b379f90e31c`

```python
            Q[:, i1:i2] = Q1
            Losses[:, i1:i2] = Losses1 / 2

            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
```

The current pivot `d = Uⱼⱼ` divides the residual, and the local update includes the pivot itself. Subtracting `((w−q)/d) · d` leaves `q` there. The remaining local columns absorb the corresponding off-diagonal terms. One multiplication updates all columns beyond the block. The reported error accumulates `(w−q)²/(2d²)` ([lean_quantizer.py, L198–L200](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/lean_quantizer.py#L198-L200)), so it is distinct from the `p = 4` objective that selected the grid.

## 6. Count stored bits and follow the handoff

[lean_quantizer.py, L202–L210](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/lean_quantizer.py#L202-L210) · commit `bc8c8ee62044a0df75ae7f85a7434b379f90e31c`

```python
        if actorder:
            Q = Q[:, invperm]
            Q_codes = Q_codes[:, invperm.cpu()]

        if isinstance(args.save_path, str) and isinstance(centroids, torch.Tensor):
            nrows, ncols = Q_codes.shape
            idx = torch.arange(0, ncols, 2)[None, :].repeat(nrows, 1).to(Q_codes.device)
            self.quantized_codes = torch.bitwise_or(torch.bitwise_left_shift(Q_codes.gather(1, idx), 4), Q_codes.gather(1, idx+1))
            self.quant_grid = centroids.cpu()
```

Both reconstructed columns and code indices return to original order. For each pair, the earlier code occupies the high four bits and the later one the low four bits. This layout requires even input width. Two- and three-bit settings reduce the codebook size but retain the same pair of four-bit slots. For a row of width `K` with 16-bit centers the payload costs `4 + 16 · 2ᵇ/K` bits per weight before file metadata. At width 4,096 and four bits that is 4.0625 bits per weight. At two bits it is 4.015625.

The save option also controls creation of the two attributes that the driver reads whenever the exponent is a float ([llama.py, L118–L123](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/llama.py#L118-L123)). Omitting `--save_path` while supplying `--exponent` leaves those attributes unset. Omitting the exponent leaves the replacement dictionary empty, so the fallback saves ordinary dense tensors with rounded values.

The calibration pass writes a dense reconstructed matrix into each live projection ([lean_quantizer.py, L212–L215](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/lean_quantizer.py#L212-L215)). Only after propagating the completed block does the driver replace the matching projections with codebook modules and save the model state ([llama.py, L125–L140](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/llama.py#L125-L140), [leanquant/leanquant_utils.py, L93–L112](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/leanquant/leanquant_utils.py#L93-L112)). The replacement casts each grid to the original projection dtype, requires FP16 or BF16 and registers the bytes as a buffer ([leanquant/leanquant_utils.py, L53–L71](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/leanquant/leanquant_utils.py#L53-L71)). The module has no projection bias term.

## 7. Inspect reload, decoding and measurement

The public loader creates the base architecture without initialization, replaces linear modules under `model.model` and loads the requested safetensors file ([leanquant/leanquant_utils.py, L114–L127](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/leanquant/leanquant_utils.py#L114-L127), [leanquant/leanquant_utils.py, L130–L149](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/leanquant/leanquant_utils.py#L130-L149)). The caller supplies the bit width to size empty grids. This assumes the same set of replacements on both sides. Limiting quantization with `--n_layers` ([llama.py, L76–L80](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/llama.py#L76-L80)) would leave dense layers for which the loader expects codebooks. The outer language-model head remains outside the replacement traversal. The loader supports device dispatch but warns about CPU placement ([leanquant/leanquant_utils.py, L151–L164](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/leanquant/leanquant_utils.py#L151-L164)).

[leanquant/leanquant_utils.py, L38–L41](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/leanquant/leanquant_utils.py#L38-L41) · commit `bc8c8ee62044a0df75ae7f85a7434b379f90e31c`

```python
    for (int i = thread_id; i < ncols / 2; i += n_threads) {
        uint8_t code = codes[row_id * ncols / 2 + i];
        dst[row_id * ncols + i * 2] = cache[code >> 4];
        dst[row_id * ncols + i * 2 + 1] = cache[code & 0xf];
```

The CuPy kernel caches each row's grid and recovers both codes with precisely the shifts and masks required by the writer ([leanquant/leanquant_utils.py, L14–L36](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/leanquant/leanquant_utils.py#L14-L36), [leanquant/leanquant_utils.py, L44–L47](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/leanquant/leanquant_utils.py#L44-L47)). Its destination is a dense weight matrix allocated by the caller.

[leanquant/leanquant_utils.py, L82–L91](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/leanquant/leanquant_utils.py#L82-L91) · commit `bc8c8ee62044a0df75ae7f85a7434b379f90e31c`

```python
        W = torch.empty(rows, cols, dtype=self.quant_grid.dtype, device=x.device)
        blocks_per_grid = (rows, )
        threads_per_block = (512, )

        with cp.cuda.Device(x.device.index):
            _gather_sub4bit(grid=blocks_per_grid, block=threads_per_block, shared_mem=2 ** bits * 2, args=[
                self.quant_grid.data_ptr(), self.weight_codes.data_ptr(), W.data_ptr(), bits, cols,
            ])

        return torch.matmul(x, W.t())
```

One CUDA block handles a row. A separate floating matrix multiplication consumes the gathered weights. The implementation saves persistent storage while allocating a full matrix on each forward. This kernel performs codebook lookup at inference. It supplies no evidence for the fused affine grid search during calibration.

Section 4 ([p. 8](https://openreview.net/pdf?id=ISqx8giekS#page=8)) lists WikiText2 and C4 perplexity and six zero-shot benchmarks. The quantization driver also includes PTB in its new evaluation set, uses complete sequences, shifts labels within each sequence and exponentiates the average cross entropy ([llama.py, L335–L343](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/llama.py#L335-L343), [llama.py, L148–L153](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/llama.py#L148-L153), [llama.py, L218–L238](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/llama.py#L218-L238)). That path evaluates the converted in-memory model. The separate task script reloads a checkpoint, defaults to FP16 unless BF16 is selected and passes the resulting model to the evaluation harness ([eval_quantized.py, L12–L30](https://github.com/LeanModels/LeanQuant/blob/bc8c8ee62044a0df75ae7f85a7434b379f90e31c/eval_quantized.py#L12-L30)).

**Verification limits.** This is a static comparison of the pinned source with the main-body algorithm. The storage figures exclude unconverted parameters, padding and runtime workspace. No downloaded code or CUDA kernels were executed. Checkpoint compatibility, throughput, peak memory and task metrics remain unverified.
