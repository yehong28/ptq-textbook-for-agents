# GANQ | How the input correlations choose a lookup table

**Pengxiang Zhao and Xiaoming Yuan.** *GANQ: GPU-Adaptive Non-Uniform Quantization for Large Language Models*, ICML 2025. [Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf) · [Archived text](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf) · [Pinned source](https://github.com/Evans-Z/GANQ/tree/176a87701fd0e07aea1ccd4f3faff84871d79f44)

Each output row has its own table of 16 real numbers at four bits. A discrete assignment chooses a table entry for each input column. GANQ alternates between the assignments and the entries. Both steps use the calibration inputs, so the best entry for a weight can be farther away than its nearest neighbor in weight space.

**Source boundary.** The checkout is `ptq/codebases/git-clones/Evans-Z/GANQ/176a87701fd0e07aea1ccd4f3faff84871d79f44` at commit `176a87701fd0e07aea1ccd4f3faff84871d79f44`. This trace follows the OPT-125M command. It compares the LLaMA path where calibration or factorization differs, then follows the optional outlier split and the saved representation.

## 1. Resolve the dataset, weight precision and optional preprocessing

**Main body.** Sections 4.1 and 4.4 ([p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=6), [p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=7), [p. 9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=9)) describe three- and four-bit per-channel weight quantization, calibration on 32 C4 sequences for OPT or 128 for LLaMA, and a cost measurement using ten iterations.

[README.md, L74–L74](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/README.md#L74-L74) · commit `176a87701fd0e07aea1ccd4f3faff84871d79f44`

```bash
    CUDA_VISIBLE_DEVICES=0 python opt.py ./opt-125m c4 --bits 4 --max_epoch 10 --nsample 32
```

[README.md, L81–L81](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/README.md#L81-L81) · commit `176a87701fd0e07aea1ccd4f3faff84871d79f44`

```bash
    CUDA_VISIBLE_DEVICES=0 python llama.py ./Llama-7b c4 --bits 4 --max_epoch 10 --nsample 128
```

The LLaMA paragraph repeats the OPT description, but the commands and parser defaults agree with the paper's **different** sample counts ([README.md, L70–L82](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/README.md#L70-L82), [opt.py, L222–L254](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/opt.py#L222-L254), [llama.py, L243–L265](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/llama.py#L243-L265)). The option is declared as `--nsamples`. Both examples use its unambiguous prefix `--nsample` with the standard argument parser. The seed is zero and the context length is 2,048. Both drivers forward `pre_process` explicitly, so the constructor's true default gives way to the CLI's false default ([opt.py, L103–L109](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/opt.py#L103-L109), [opt.py, L256–L264](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/opt.py#L256-L264), [llama.py, L117–L124](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/llama.py#L117-L124), [llama.py, L267–L275](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/llama.py#L267-L275), [lut_quant.py, L6–L27](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/lut_quant.py#L6-L27)).

**Which data enters the objective.** The C4 loader chooses documents from the first training shard until each tokenized document exceeds the requested length. It samples a contiguous span and constructs labels ([datautils.py, L57–L78](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/datautils.py#L57-L78)). During calibration only the token IDs reach the model. A temporary first decoder block stores the embedded input and attention mask, then raises an exception caught by the outer loop ([opt.py, L35–L68](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/opt.py#L35-L68)). No task loss or backward pass is needed.

## 2. Reduce all tokens to one matrix per projection

**Main body.** Section 3.1, Eqs. (1)–(2) ([p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=4)) minimize the squared output error of each row. Section 3.2, Eqs. (8)–(10) ([p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=5)) express the same quantity using H = XXᵀ. Here X stacks input vectors as columns.

[opt.py, L95–L101](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/opt.py#L95-L101) · commit `176a87701fd0e07aea1ccd4f3faff84871d79f44`

```python
        handles = []
        for name in gpts:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]
        for h in handles:
            h.remove()
```

[ganq.py, L38–L44](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/ganq.py#L38-L44) · commit `176a87701fd0e07aea1ccd4f3faff84871d79f44`

```python
        if isinstance(self.layer, nn.Linear) or isinstance(self.layer, transformers.Conv1D):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()

        inp = inp.float()
        self.XXt += inp @ inp.T
```

The driver finds linear modules inside each decoder block ([modelutils.py, L11–L19](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/modelutils.py#L11-L19), [opt.py, L83–L94](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/opt.py#L83-L94)). Hooks collect all their second moments before any matrix in that block changes. For input [batch, tokens, n], flattening and transposing produces n rows, one per input coordinate. The accumulator adds outer products in floating point without division by the sequence count. The stored matrix has size n × n for every output width m ([ganq.py, L17–L31](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/ganq.py#L17-L31)). Each row can use that same H while retaining a different assignment and table.

**Order across the network.** After fitting all projections the driver replays the block with the edited matrices. It swaps buffers so that the next block sees the quantized prefix ([opt.py, L103–L120](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/opt.py#L103-L120)). LLaMA normally follows the same pattern. Its optional `--true-sequential` splits a block into Q/K/V, attention output, up/gate and down. It runs the calibration examples again for each group, so the last group can see changes to earlier projections within the block ([llama.py, L83–L134](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/llama.py#L83-L134), [llama.py, L284–L288](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/llama.py#L284-L288)). The README omits that switch.

## 3. Distinguish the matrix used for fitting from the one used for selection

**Main body.** Remark 3.1 ([p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=5)) allows regularizing the Gram matrix when Cholesky would fail. Appendix A, Eqs. (23)–(24) ([p. 13](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=13)) gives the componentwise adjustment used in this release.

[lut_quant.py, L47–L52](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/lut_quant.py#L47-L52) · commit `176a87701fd0e07aea1ccd4f3faff84871d79f44`

```python
        if self.model_type == "opt":
            dead = torch.diag(self.XXt) == 0
            self.XXt[dead, dead] = 1
            self.W[:, dead] = torch.mean(self.W[:, ~dead], dim=1, keepdim=True)
            offset = (torch.sum(torch.abs(self.XXt), dim=1) - 2 * torch.diag(self.XXt)).clamp(min=1e-8)
            self.L = torch.linalg.cholesky(self.XXt + torch.diag(offset))
```

[lut_quant.py, L61–L64](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/lut_quant.py#L61-L64) · commit `176a87701fd0e07aea1ccd4f3faff84871d79f44`

```python
        self.LLt = self.L @ self.L.T
        self.WLLt = self.W @ self.LLt
        self.WL = self.W @ self.L
        self.WXXt = self.W @ self.XXt
```

**OPT.** A feature whose Gram diagonal is zero was inactive on the calibration set. The implementation changes its diagonal to one and replaces its weights by each row's mean over the active columns. It then always adds an adaptive offset. Each diagonal receives the larger of 10⁻⁸ and the absolute off-diagonal row sum minus the current diagonal. The LLaMA branch first attempts the unadjusted factorization and uses the offset only after an exception ([lut_quant.py, L53–L58](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/lut_quant.py#L53-L58)).

Call the repaired OPT matrix H and the matrix factored by Cholesky G. Then G = H + diag(offset). The assignment step uses WL, the table update uses G and WG, and the best-iteration test later uses H. The precomputed `WXXt` does not enter either update. A repair that looks like a numerical implementation detail can therefore change the ranking of candidate assignments during the fit.

## 4. Seed the table and assign entries from right to left

**Main body.** Algorithm 1 ([p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=6)) takes an initial table as input. Equation (3) ([p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=4)) defines the discrete subproblem. Equations (15)–(22) and Figure 2 ([p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=5), [p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=6)) motivate the reverse triangular sweep that approximates it.

[lut_quant.py, L69–L74](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/lut_quant.py#L69-L74) · commit `176a87701fd0e07aea1ccd4f3faff84871d79f44`

```python
    def initialize_T(self, W, seg_levels=None, seg_boundaries=None):
        if self.bits == 4:
            seg_levels = seg_levels or [2, 6, 6, 2] if self.sparsity > 0 else seg_levels or [3, 5, 5, 3]
            seg_boundaries = seg_boundaries or [0.0, 0.25, 0.5, 0.75, 1.0]
            assert sum(seg_levels) == self.num_levels, "Number of levels must sum up to total num_levels."
            return init_t_4bit(W, seg_levels, seg_boundaries)
```

[utils.py, L14–L18](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/utils.py#L14-L18) · commit `176a87701fd0e07aea1ccd4f3faff84871d79f44`

```python
        seg_start = W_min + range_vals * seg_start_ratio
        seg_end = W_min + range_vals * seg_end_ratio
        seg_lin = torch.linspace(0, 1, steps=levels, device=W.device)
        seg_T = seg_start.unsqueeze(1) + (seg_end - seg_start).unsqueeze(1) * seg_lin.unsqueeze(0)
        T_segments.append(seg_T)
```

At four bits without outlier splitting, each row's min-to-max interval is divided into four equal-width segments. The segments contribute 3, 5, 5 and 3 entries. Both endpoints are included in each segment. For a nonconstant row that gives 16 slots but only **13 distinct values** in exact arithmetic, because three boundaries are shared. A nearest-entry tie can leave a slot unused. The three-bit initializer instead interpolates the row's sorted values, using counts 2, 4 and 2 across percentile intervals separated at 20% and 80%, omitting each repeated start ([lut_quant.py, L75–L79](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/lut_quant.py#L75-L79), [utils.py, L22–L62](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/utils.py#L22-L62)).

[lut_quant.py, L116–L123](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/lut_quant.py#L116-L123) · commit `176a87701fd0e07aea1ccd4f3faff84871d79f44`

```python
        for i in range(self.n - 1, -1, -1):
            residuals = self.WL[:, i] - torch.sum(W_q[:, i + 1:] * self.L[i + 1:, i], dim=1)
            candidates = T * self.L[i, i]
            
            differences = torch.abs(candidates - residuals.unsqueeze(1))
            closest_indices = torch.argmin(differences, dim=1)
            W_q[:, i] = T.gather(1, closest_indices.unsqueeze(1)).squeeze(1)
            S[torch.arange(self.m), closest_indices, i] = 1
```

**Match to Eq. (22).** At column j the code subtracts contributions of already assigned columns from column j of WL. The result is W[:,j] L[j,j] plus the later residuals weighted by L[:,j]. Comparing this quantity to each entry times L[j,j] is equivalent to dividing by the positive diagonal before nearest lookup. Each step operates across all rows at once, while the columns remain sequential. The release recomputes this suffix sum from the working reconstruction. Its dense one-hot tensor has shape [m, 16, n] at four bits ([lut_quant.py, L111–L115](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/lut_quant.py#L111-L115)).

**Two-column check.** Let the row be (0.4, 0.4), the table be (0, 1), and the lower triangular factor have unit diagonals and L[1,0] = 0.5. The right entry becomes zero. The left target becomes 0.4 + 0.5 × 0.4 = 0.6, selecting one. Independent weight rounding would have chosen zero at both positions. This two-level illustration isolates the assignment rule. The program itself accepts only three or four bits.

## 5. Refit the values and select one iteration for the whole matrix

**Main body.** Section 3.2, Eqs. (4)–(7) ([p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=4)) solve the continuous subproblem by a Moore–Penrose inverse. Algorithm 1 ([p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=6)) returns the table and integer query matrix from iteration K.

[lut_quant.py, L129–L138](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/lut_quant.py#L129-L138) · commit `176a87701fd0e07aea1ccd4f3faff84871d79f44`

```python
        St = S.transpose(-1, -2)
        SLLt = S @ self.LLt
        SLLtSt = torch.matmul(SLLt, St)

        numerator = torch.matmul(self.WLLt.unsqueeze(1), St)
        denominator = torch.linalg.pinv(SLLtSt.to(torch.float64)).to(torch.float32)

        T = torch.matmul(numerator, denominator)
        
        return T.squeeze(1)
```

For fixed assignments S, the normal equation per row is T (S G Sᵀ) = W G Sᵀ. The batched code computes the 16 × 16 denominator per row, takes its pseudoinverse in FP64, and casts that result back to FP32 before multiplying. If a table slot is unused, the corresponding row and column of the denominator vanish. A pseudoinverse still gives a solution in this singular case.

[lut_quant.py, L145–L150](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/lut_quant.py#L145-L150) · commit `176a87701fd0e07aea1ccd4f3faff84871d79f44`

```python
        for _ in range(self.max_epoch):
            S = self.update_S(T)
            T = self.update_T(S)

            residual = self.W - self.dequantization(T, S)
            current_diff = torch.trace(residual.T @ residual @ self.XXt).item()
```

[lut_quant.py, L152–L154](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/lut_quant.py#L152-L154) · commit `176a87701fd0e07aea1ccd4f3faff84871d79f44`

```python
            if current_diff < best_diff:
                best_S, best_T = S.detach(), T.detach()
                best_diff = current_diff
```

The loop performs all ten assignment–refit cycles. Each score is the trace of EᵀE H for reconstruction error E, equivalent to the sum of the rowwise output losses for H. A strict decrease replaces both saved tensors together. The winner is **one iteration for the entire projection**, with the earlier iteration winning exact ties. The code can keep an earlier pair than Algorithm 1's last pair, especially because the assignment is greedy and the fitted curvature can differ from the scoring curvature.

**Optional normalization.** With `--pre_process` each row is centered at its median and divided by its interquartile range plus 10⁻⁸ ([lut_quant.py, L42–L44](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/lut_quant.py#L42-L44), [utils.py, L65–L75](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/utils.py#L65-L75)). The trace is computed in those units. Undoing normalization only after selection effectively weights each physical row error by the reciprocal squared range when comparing iterations. This effect is absent from the README example.

## 6. Check precisely how outliers return

**Main body.** Section 3.3 ([p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=6)) describes a sparse outlier component and a quantized dense component. Section 4.3 ([p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=8)) discusses the cost of their separate operations.

[lut_quant.py, L103–L109](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/lut_quant.py#L103-L109) · commit `176a87701fd0e07aea1ccd4f3faff84871d79f44`

```python
        outliers = (self.W >= cutoff_values) | (self.W <= lower_cutoff_values)
        outlier_mask[outliers] = 1.0
        
        S_prime = self.W * outlier_mask
        W_prime = self.W - S_prime
        
        return W_prime, S_prime, row_mask
```

Positive `--sparsity` activates the split before normalization and changes the four-bit segment counts to 2, 6, 6 and 2 ([lut_quant.py, L36–L44](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/lut_quant.py#L36-L44), [lut_quant.py, L69–L74](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/lut_quant.py#L69-L74)). The implementation takes both tails of each sorted row. It uses inclusive cutoffs with index offsets, so the requested fraction is an input to the cutoff calculation, without an exact cardinality guarantee ([lut_quant.py, L84–L104](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/lut_quant.py#L84-L104)). The optional `full_rows` selects entire high-variance rows to preserve. This branch uses `self.S` for sparse **values**, distinct from the local one-hot assignment tensor `S`.

[lut_quant.py, L156–L163](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/lut_quant.py#L156-L163) · commit `176a87701fd0e07aea1ccd4f3faff84871d79f44`

```python
        if self.max_epoch > 0:
            if self.pre_process:
                best_T = denormalize(best_T, self.median, self.iqr)
            self.W = self.dequantization(best_T, best_S)
            if self.sparsity > 0:
                self.W = self.W * self.row_mask + self.S

        return self.W
```

**Why individual outliers can change.** The code computes `row_mask` before marking individual outliers ([lut_quant.py, L87–L104](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/lut_quant.py#L87-L104)). Entire reserved rows therefore suppress the reconstructed dense contribution. An isolated outlier on another row is replaced by zero before fitting, but its reconstructed value at that location can be nonzero. Adding the original sparse value afterward gives the original outlier **plus** that approximation to zero. The chosen table need not include an exact zero.

## 7. Inspect the model used for evaluation and saving

**Main body.** Section 4.1 ([p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=7)) specifies perplexity on WikiText-2, PTB and C4. Section 4.3 ([p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/zhao25ae/zhao25ae.pdf#page=8)) reports 1,024-token generation with a separate LUT inference kernel. These measurements require different execution paths.

[ganq.py, L61–L63](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/ganq.py#L61-L63) · commit `176a87701fd0e07aea1ccd4f3faff84871d79f44`

```python
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.layer.weight.data = W.reshape(self.layer.weight.shape).to(self.layer.weight.data.dtype)
```

[opt.py, L287–L295](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/opt.py#L287-L295) · commit `176a87701fd0e07aea1ccd4f3faff84871d79f44`

```python
    for dataset in ['wikitext2', 'ptb', 'c4']:
        dataloader, testloader = get_loaders(
            dataset, seed=args.seed, model=args.model, seqlen=model.seqlen
        )
        print(dataset)
        opt_eval(model, testloader, DEV, dataset, args.log_wandb)

    if args.save:
        model.save_pretrained(args.save)
```

The fitter returns a dense tensor after multiplying the winning table by the one-hot selectors ([lut_quant.py, L66–L67](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/lut_quant.py#L66-L67), [ganq.py, L46–L56](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/ganq.py#L46-L56)). It writes this tensor into the original module in its original dtype. The evaluator processes complete windows, runs the ordinary decoder and output head, and exponentiates the mean shifted cross-entropy ([opt.py, L123–L129](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/opt.py#L123-L129), [opt.py, L175–L211](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/opt.py#L175-L211)). The C4 evaluation stream joins 1,100 validation documents and caps the length at 256 windows ([datautils.py, L80–L88](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/datautils.py#L80-L88)). The LLaMA script has the same three evaluation datasets and optional model save ([llama.py, L292–L311](https://github.com/Evans-Z/GANQ/blob/176a87701fd0e07aea1ccd4f3faff84871d79f44/llama.py#L292-L311)).

**Representation boundary.** The example omits `--save`. If supplied, this path saves the existing model with reconstructed weights. Algorithm 1's table and integer indices are not exported here as a packed checkpoint. The nominal three- or four-bit assignment width therefore does not determine this file's byte count. The README path also supplies no measurement of the sparse or LUT kernel's decoding speed.

**Verification limits.** This walkthrough compares the paper with source at the stated revision and uses independent arithmetic examples. No downloaded code, dataset, model, generation kernel or benchmark was run.
