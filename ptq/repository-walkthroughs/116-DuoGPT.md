# DuoGPT | What does the dense calibration pass repair?

**Ruokai Yin, Yuhang Li, Donghyun Lee and Priyadarshini Panda.** *DuoGPT: Training-free Dual Sparsity through Activation-aware Pruning in LLMs*, NeurIPS 2025. [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/d7e7ab160ebcece4f80d1315f957a5ce-Paper-Conference.pdf) · [Archived text](https://proceedings.neurips.cc/paper_files/paper/2025/file/d7e7ab160ebcece4f80d1315f957a5ce-Paper-Conference.pdf) · [Pinned source](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/tree/8aaaec8e04efebd5e0c55a13377e671b84748589)

A token-dependent activation mask changes the input to a pruned linear layer. Even perfectly compensating the removed weights on that sparse input can leave its output far from the dense model's output. DuoGPT uses a second, dense pass to estimate the discrepancy. The release scales its contribution in both the mask score and the compensation update.

**Source boundary.** The checkout is `ptq/codebases/git-clones/Intelligent-Computing-Lab-Panda/DuoGPT/8aaaec8e04efebd5e0c55a13377e671b84748589` at commit `8aaaec8e04efebd5e0c55a13377e671b84748589`. The README points to another repository for updates and describes the local release as a proof of concept ([README.md, L20–L30](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/README.md#L20-L30), [README.md, L50–L63](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/README.md#L50-L63)). This trace follows the pinned `fake_prune` example and separates its accuracy evaluation from the throughput setup.

## 1. Select the dual-sparse calibration route

**Main body.** Section 3 ([p. 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/d7e7ab160ebcece4f80d1315f957a5ce-Paper-Conference.pdf#page=3)) applies magnitude-based pruning per token. Section 5 and Table 1 ([p. 8](https://proceedings.neurips.cc/paper_files/paper/2025/file/d7e7ab160ebcece4f80d1315f957a5ce-Paper-Conference.pdf#page=8)) pair 50% weight sparsity with 50% activation sparsity, using 128 sequences of 2,048 tokens from C4.

[fake_prune/run_example.sh, L9–L17](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/run_example.sh#L9-L17) · commit `8aaaec8e04efebd5e0c55a13377e671b84748589`

```bash
 python main.py --model 'meta-llama/Llama-2-7b-hf' \
 --cal_dataset c4 \
 --sparsity 0.5 \
 --a_sparsity 0.5 \
 --use_v2 \
 --act_order \
 --enable_ap_calibration \
 --lm_ppl \
 --lm_eval \
```

The parser supplies seed zero, 128 samples, length 2,048, a 128-column block, zero for the N:M pruning parameters and 16-bit weight precision ([fake_prune/utils.py, L81–L109](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/utils.py#L81-L109), [fake_prune/utils.py, L137–L157](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/utils.py#L137-L157)). The script overrides the default calibration dataset and enables activation pruning during calibration. Its last two flags also turn on experiment logging ([fake_prune/run_example.sh, L18–L19](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/run_example.sh#L18-L19), [fake_prune/main.py, L22–L28](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/main.py#L22-L28)).

[fake_prune/main.py, L46–L58](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/main.py#L46-L58) · commit `8aaaec8e04efebd5e0c55a13377e671b84748589`

```python
        if args.sparsity > 0:
            original_seqlen = model.seqlen
            model.seqlen = args.seqlen
            trainloader = data_utils.get_loaders(
                args.cal_dataset, nsamples=args.nsamples,
                seed=args.seed, model=args.model,
                seqlen=args.seqlen, eval_mode=False)
            if args.use_v2:
                _ = duogpt_utils.duogpt_fwrd(model, trainloader, utils.DEV, args)
            elif args.use_wanda:
                wanda_utils.prune_wanda(model, trainloader, utils.DEV, args)
            else:
                _ = sparsegpt_utils.sparsegpt_fwrd(model, trainloader, utils.DEV, args)
```

`--use_v2` selects `duogpt_fwrd`. Without it the other branches choose Wanda or SparseGPT. The C4 loader samples a document from the first training shard, then a contiguous window inside it ([fake_prune/data_utils.py, L48–L66](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/data_utils.py#L48-L66)). There is an edge case in the upper bound. A document of exactly 2,048 tokens passes the length check but gives `randint(0, -1)`. Whether the sampled documents encounter that case is unverified.

## 2. Distinguish a runtime activation mask from a fixed weight mask

**Main body.** Section 4.1 and Figure 2(a) ([p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/d7e7ab160ebcece4f80d1315f957a5ce-Paper-Conference.pdf#page=4)) describe two ways of skipping work. Removing a weight permanently eliminates one scalar. A zero activation suppresses the use of the entire associated feature column for that token.

The driver wraps linears throughout the model, then configures the wrappers in the decoder stack ([fake_prune/main.py, L15–L19](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/main.py#L15-L19), [fake_prune/main.py, L29–L38](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/main.py#L29-L38), [fake_prune/quant_utils.py, L83–L109](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/quant_utils.py#L83-L109)). A fresh wrapper starts at zero activation sparsity. The language-model head therefore remains outside the decoder's 50% setting ([fake_prune/quant_utils.py, L31–L53](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/quant_utils.py#L31-L53)).

[fake_prune/quant_utils.py, L18–L22](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/quant_utils.py#L18-L22) · commit `8aaaec8e04efebd5e0c55a13377e671b84748589`

```python
    thresh = torch.sort(torch.abs(x), dim=-1)[0][:, :, int(x.shape[-1] * sparsity)].unsqueeze(-1)

    # thresh, _ = torch.kthvalue(torch.abs(x),int(x.shape[-1] * sparsity))
    mask = torch.abs(x) >= thresh
    return x * mask
```

Each token gets its own threshold from the sorted absolute features. At width 4,096 the cutoff is the value at zero-based index 2,048. With distinct nonzero magnitudes the lower 2,048 are removed. Ties at the cutoff survive. For a row with magnitudes $[1,2,2,3]$, the nominal 50% rule removes only the first entry. Thus the requested fraction controls the order statistic, while the realized nonzero count also depends on the data.

[fake_prune/quant_utils.py, L77–L80](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/quant_utils.py#L77-L80) · commit `8aaaec8e04efebd5e0c55a13377e671b84748589`

```python
    def forward(self, x):
        x = self.pruner(x)
        x = self.module(x)
        return x
```

The wrapper calls the underlying linear **after** applying the mask. This order determines which inputs a hook on `q_proj.module` sees.

## 3. Pair the dense and sparse histories of every projection

**Main body.** Section 4.2, Eqs. (2)–(3) ([p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/d7e7ab160ebcece4f80d1315f957a5ce-Paper-Conference.pdf#page=4), [p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/d7e7ab160ebcece4f80d1315f957a5ce-Paper-Conference.pdf#page=5)) target the dense model response $w\widetilde X$ while evaluating the modified row on $\widehat X$. The corresponding residual is $r=w(\widetilde X-\widehat X)$. The inputs can differ both because of this token's mask and because previous layers have already been pruned.

The calibration driver disables the cache and captures first-layer inputs, the attention mask and position embeddings ([fake_prune/duogpt_utils.py, L238–L261](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L238-L261), [fake_prune/duogpt_utils.py, L270–L285](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L270-L285)). It clones the input buffer to start a separate dense trajectory.

[fake_prune/duogpt_utils.py, L316–L324](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L316-L324) · commit `8aaaec8e04efebd5e0c55a13377e671b84748589`

```python
        sequential = [
            ['self_attn.k_proj.module', 'self_attn.v_proj.module', 'self_attn.q_proj.module'],
            ['self_attn.o_proj.module'],
            ['mlp.up_proj.module', 'mlp.gate_proj.module'],
            ['mlp.down_proj.module']
        ]

    fp_inputs_cache = FPInputsCache(sequential)
    fp_inps = inps.clone()
```

Each decoder block first runs on the dense trajectory with activation sparsity disabled. The cache saves detached, transposed **inputs** for each underlying linear before any weight in that block is pruned ([fake_prune/duogpt_utils.py, L187–L211](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L187-L211), [fake_prune/duogpt_utils.py, L326–L346](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L326-L346)). It then re-enables activation sparsity and replays the working trajectory once per group. Thus the output projection sees pruned QKV weights and the down projection sees pruned up and gate weights.

[fake_prune/duogpt_utils.py, L367–L376](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L367-L376) · commit `8aaaec8e04efebd5e0c55a13377e671b84748589`

```python
            first_module_name = list(subset.keys())[0]
            handle = subset[first_module_name].register_forward_hook(add_batch(first_module_name))

            for j in range(args.nsamples):
                if opt_type:
                    outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]
                else:
                    outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask,
                            position_embeddings=position_embeddings)[0]
            handle.remove()
```

[fake_prune/duogpt_utils.py, L379–L383](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L379-L383) · commit `8aaaec8e04efebd5e0c55a13377e671b84748589`

```python
            for name in subset:
                if name != first_module_name:
                    gpts[name].H = gpts[first_module_name].H
                    gpts[name].dXXT = gpts[first_module_name].dXXT
                    gpts[name].dXdXT = gpts[first_module_name].dXdXT #! New for DuoGPT
```

Only the first module in each group accumulates sparse input statistics. Its siblings reuse the resulting tensors. For example, query, key and value consume the same hidden state, and the deterministic per-token mask gives them the same sparse input. The code assigns tensor references directly. If a feature has an exactly zero Gram diagonal, the first sibling's in-place repair at [fake_prune/duogpt_utils.py, L64–L71](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L64-L71) can change what the next sibling sees. The later activation-order indexing occurs after that repair.

After all four groups, another pass computes the finished block's output, clears the dense input cache and swaps the sparse buffers for the next block ([fake_prune/duogpt_utils.py, L399–L413](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L399-L413)). The dense history advances separately before these changes.

## 4. Convert paired samples into three sufficient statistics

**Main body.** Section 4.3, Eqs. (4)–(6) ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/d7e7ab160ebcece4f80d1315f957a5ce-Paper-Conference.pdf#page=5), [p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/d7e7ab160ebcece4f80d1315f957a5ce-Paper-Conference.pdf#page=6)) replaces repeated full output-residual updates with per-feature contributions. The prose immediately after Eq. (4) writes the residual with the opposite sign to Eq. (2). The implementation follows the dense-minus-sparse convention used in Algorithm 1 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/d7e7ab160ebcece4f80d1315f957a5ce-Paper-Conference.pdf#page=7)).

[fake_prune/duogpt_utils.py, L40–L52](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L40-L52) · commit `8aaaec8e04efebd5e0c55a13377e671b84748589`

```python
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.dXXT *= self.nsamples / (self.nsamples + tmp)
        self.dXdXT *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(1 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())

        #! DuoGPT's feature
        dX = self.fp_inp[0].float() * math.sqrt(1 / self.nsamples) - inp
        self.dXXT += dX.matmul(inp.t())
        self.dXdXT += torch.sum(dX**2, dim=1)
        
        del self.fp_inp[0]
```

Before this recurrence, the code counts sequences and flattens token positions into columns ([fake_prune/duogpt_utils.py, L31–L38](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L31-L38)). The cache is consumed in order. Writing $N$ for the sequence count and $\Delta X=\widetilde X-\widehat X$, the tensors have the following meanings.

| Source name | Accumulated statistic | Role |
|---|---|---|
| `H` | $\widehat X\widehat X^\top/N$ | Curvature of the sparse input |
| `dXXT` | $\Delta X\widehat X^\top/N$ | Correlation between missing information and retained inputs |
| `dXdXT` | $\operatorname{diag}(\Delta X\Delta X^\top)/N$ | Per-feature discrepancy energy $a$ |

The two square arrays and one vector are allocated per input width ([fake_prune/duogpt_utils.py, L19–L29](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L19-L29)). The code never needs to materialize an output residual for every candidate weight. Negating $\Delta X$ would preserve the last row of this table while reversing the cross-correlation term.

## 5. Match the triangular factors and residual coefficient

**Main body.** Figure 2(b) ([p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/d7e7ab160ebcece4f80d1315f957a5ce-Paper-Conference.pdf#page=4)) and the derivation of $U$, $b$, $c$ and $D$ ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/d7e7ab160ebcece4f80d1315f957a5ce-Paper-Conference.pdf#page=6)) use a lower-triangular $L$ with $H^{-1}=LL^\top$. The source name `Hinv` eventually denotes an upper factor.

The script enables ordinary activation order. The code sorts the sparse Gram diagonal in descending order, reindexes the weight columns, both axes of the two square statistics and the discrepancy vector, then records an inverse permutation ([fake_prune/duogpt_utils.py, L74–L91](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L74-L91)). Neither the blockwise alternative nor the extra cross-correlation sort is enabled ([fake_prune/utils.py, L101–L109](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/utils.py#L101-L109)).

[fake_prune/duogpt_utils.py, L96–L101](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L96-L101) · commit `8aaaec8e04efebd5e0c55a13377e671b84748589`

```python
        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp
        Hinv = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(Hinv)
        Hinv = torch.linalg.cholesky(Hinv, upper=True)
```

The script leaves `--percdamp` at 0.01 ([fake_prune/utils.py, L91–L98](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/utils.py#L91-L98)). Appendix B.1 ([p. 18](https://proceedings.neurips.cc/paper_files/paper/2025/file/d7e7ab160ebcece4f80d1315f957a5ce-Paper-Conference.pdf#page=18)) specifies 0.1. The example therefore adds one tenth of the reported diagonal shift for a given mean diagonal. The final upper factor is $F=L^\top$ for the regularized system.

[fake_prune/duogpt_utils.py, L104–L109](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L104-L109) · commit `8aaaec8e04efebd5e0c55a13377e671b84748589`

```python
        mask_triangle = torch.ones_like(Hinv).triu_(diagonal=1)
        dXXTL = self.dXXT @ Hinv.T
        P = alpha * (dXXTL * mask_triangle) @ Hinv
        dXXTL2 = torch.sum((dXXTL*mask_triangle)**2, dim=1)
        lP_COE4 = 2*torch.diag(dXXTL)/torch.diag(Hinv)
        del self.dXXT
```

Let $C$ denote `dXXT`. Then `dXXTL` is $CF^\top=CL$, the paper's intermediate $Q$. Applying the strictly upper mask gives $U$. The squared row sums are $b$, and `lP_COE4` already includes the factor two in $2c$. The array `P` here stores $\alpha U F$, the scaled compensation matrix. Algorithm 1 uses the name $P$ for the selected weights instead.

## 6. Select the block mask and account for ties

**Main body.** Equation (7) and Algorithm 1 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/d7e7ab160ebcece4f80d1315f957a5ce-Paper-Conference.pdf#page=7)) write the residual terms as $a-b+2c$. The release introduces a separate multiplier.

[fake_prune/duogpt_utils.py, L134–L139](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L134-L139) · commit `8aaaec8e04efebd5e0c55a13377e671b84748589`

```python
                    #! Fold the division into a multiplication of scale will result into small deviation.
                    #! Scale by alpha to align with the updates.
                    tmp = W1 ** 2 / torch.diag(Hinv1).reshape((1, -1)) ** 2 + W1**2 * (Lp_coe2-Lp_coe3+Lp_coe4) * alpha

                    thresh = torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)] #! Keep using this method to align with SparseGPT.
                    mask1 = tmp <= thresh
```

The driver passes `args.scale_alpha` into `fasterprune` ([fake_prune/duogpt_utils.py, L385–L396](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L385-L396)). Its default is 0.125 ([fake_prune/utils.py, L137–L146](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/utils.py#L137-L146)). A weight $w_{ij}$ receives the score

$$
w_{ij}^{2}\left[F_{jj}^{-2}+0.125(a_j-b_j+2c_j)\right].
$$

Only the three extra terms receive the multiplier. The same factor scales the compensation matrix in Section 5 above. This changes their importance relative to the SparseGPT term. The $\alpha$ in Theorem 1, Eq. (8) ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/d7e7ab160ebcece4f80d1315f957a5ce-Paper-Conference.pdf#page=7)), is defined as a spectral stability constant. The source gives no identification of that constant with this tuning parameter.

The unstructured mask covers the entire output-by-128 tile. It is selected once at the start of the tile, after corrections from earlier tiles ([fake_prune/duogpt_utils.py, L114–L130](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L114-L130)). With $M$ distinct scores the inclusive comparison selects $\lfloor M p^w\rfloor+1$ entries. A $4096\times128$ tile at 50% therefore marks 262,145 entries, and tied scores can increase that count. Unlike the activation cutoff, ties here are removed.

## 7. Follow the two updates through one column

**Main body.** Algorithm 1 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/d7e7ab160ebcece4f80d1315f957a5ce-Paper-Conference.pdf#page=7)) performs both immediate within-block compensation and delayed compensation to later blocks. The implementation uses `Q` for the output weights.

[fake_prune/duogpt_utils.py, L153–L163](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L153-L163) · commit `8aaaec8e04efebd5e0c55a13377e671b84748589`

```python
                q = w.clone()
                q[mask1[:, i]] = 0
                
                if hasattr(self, 'quantizer'):
                    q = self.quantizer.quantize(q.unsqueeze(1)).flatten()

                Q1[:, i] = q

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0)) - w.unsqueeze(1).matmul(P1[i, i:].unsqueeze(0))#! V2
                Err1[:, i] = err1
```

A removed entry gives $q=0$. A retained entry keeps its current value in the example. The expression subtracts the normalized pruning error times the inverse-factor row and **adds** the activation correction from the current weight. For a retained weight the first term vanishes, but the second may still change later columns. With identical dense and sparse inputs every term built from $\Delta X$ vanishes, leaving the ordinary curvature correction.

[fake_prune/duogpt_utils.py, L165–L174](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L165-L174) · commit `8aaaec8e04efebd5e0c55a13377e671b84748589`

```python
            Q[:, i1:i2] = Q1

            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:]) - W1.matmul(P[i1:i2, i2:])#! lazy batch update

        torch.cuda.synchronize()

        if actorder:
            Q = Q[:, invperm]

        self.layer.weight.data = Q.reshape(self.layer.weight.shape).to(self.layer.weight.data.dtype)
```

The cross-block multiplication uses the updated working tile `W1`. Inside the column loop the activation correction uses the current column before the in-place update. At the end the inverse permutation restores the original channel order, and the layer receives the selected weights cast back to its original dtype.

**Optional quantization.** Table 4 ([p. 10](https://proceedings.neurips.cc/paper_files/paper/2025/file/d7e7ab160ebcece4f80d1315f957a5ce-Paper-Conference.pdf#page=10)) also reports INT8 and INT4. Setting `w_bits` below 16 attaches an asymmetric quantizer with `grouprows=128` ([fake_prune/duogpt_utils.py, L351–L359](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L351-L359)). It fits before pruning and rounds each masked column before error feedback ([fake_prune/duogpt_utils.py, L57–L62](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L57-L62), [fake_prune/duogpt_utils.py, L153–L161](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/duogpt_utils.py#L153-L161)). The grouping axis matters.

[fake_prune/quant_utils.py, L190–L195](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/quant_utils.py#L190-L195) · commit `8aaaec8e04efebd5e0c55a13377e671b84748589`

```python
        shape = x.shape
        if self.perchannel:
            if weight:
                x = x.flatten(1)
                if self.grouprows > 1: 
                    x = x.reshape((x.shape[0] // self.grouprows, -1))
```

The range covers 128 adjacent output rows and all their input columns. The implementation repeats each fitted scale and zero point across those rows ([fake_prune/quant_utils.py, L207–L224](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/quant_utils.py#L207-L224), [fake_prune/quant_utils.py, L252–L259](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/quant_utils.py#L252-L259)). The driver hardcodes that grouping even though a separate `--group_size` option exists. This branch is inactive in the example.

## 8. Bound the inference and storage claims

**Main body.** Section 5, Figure 3 ([p. 9](https://proceedings.neurips.cc/paper_files/paper/2025/file/d7e7ab160ebcece4f80d1315f957a5ce-Paper-Conference.pdf#page=9)) analyzes the fraction of weights fetched. The limitations on [p. 10](https://proceedings.neurips.cc/paper_files/paper/2025/file/d7e7ab160ebcece4f80d1315f957a5ce-Paper-Conference.pdf#page=10) explicitly distinguish that opportunity from the activation-sparse kernel used in the throughput study. Appendix B.2 ([p. 18](https://proceedings.neurips.cc/paper_files/paper/2025/file/d7e7ab160ebcece4f80d1315f957a5ce-Paper-Conference.pdf#page=18)) identifies the TEAL and fast-gpt timing setup.

The example reinstates the activation fraction on the decoder stack for evaluation. Optional saving serializes the model state dictionary, and reload reads it into a model whose linears are already wrapped ([fake_prune/main.py, L40–L45](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/main.py#L40-L45), [fake_prune/main.py, L63–L81](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/main.py#L63-L81)). The fraction itself is a Python attribute on the pruner, so the invocation determines the runtime mask. The wrapper sorts each token, multiplies by a mask and calls the original linear. It keeps zero-valued entries inside ordinary tensors. The separate TEAL utility instead estimates a fixed threshold from a distribution and tests strict magnitude exceedance ([fake_prune/teal_utils.py, L191–L205](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/teal_utils.py#L191-L205)).

[fake_prune/eval_utils.py, L141–L149](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/eval_utils.py#L141-L149) · commit `8aaaec8e04efebd5e0c55a13377e671b84748589`

```python
        lm_logits = model.lm_head(hidden_states)
        shift_logits = lm_logits[:, :-1, :]
        shift_labels = input_ids[i][:, 1:]
        loss = loss_fct(shift_logits.permute(0, 2, 1), shift_labels)
        neg_log_likelihood = loss.float().mean(dim=1) #! shape of loss here is (batch_size)
        nlls.append(neg_log_likelihood)
    nlls_tensor = torch.cat(nlls) #!(nbatches x batch_size)
    ppl = torch.exp(nlls_tensor.mean())
    model.config.use_cache = use_cache
```

The WikiText-2 evaluator disables cache use, truncates to complete windows, replays decoder layers by batch and exponentiates mean shifted cross-entropy ([fake_prune/eval_utils.py, L23–L24](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/eval_utils.py#L23-L24), [fake_prune/eval_utils.py, L43–L48](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/eval_utils.py#L43-L48), [fake_prune/eval_utils.py, L97–L116](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/eval_utils.py#L97-L116)). The default harness tasks are PIQA, HellaSwag, ARC-Easy, ARC-Challenge and WinoGrande, matching the five task columns in Table 1 ([fake_prune/utils.py, L178–L189](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/utils.py#L178-L189), [fake_prune/main.py, L123–L144](https://github.com/Intelligent-Computing-Lab-Panda/DuoGPT/blob/8aaaec8e04efebd5e0c55a13377e671b84748589/fake_prune/main.py#L123-L144)). Neither evaluation measures compressed weight traffic or demonstrates a dual-sparse kernel.

**Verification limits.** The evidence is a static trace of the pinned repository, the archived paper and calculations on the masking rules. No downloaded code, model loading, logging, calibration, tests or benchmarks were executed.
