# NeUQI | Solve for a floating zero-point inside a two-stage scale search

**Li Lin, Xinyu Hu and Xiaojun Wan.** *NeUQI: Near-Optimal Uniform Quantization Parameter Initialization for Low-Bit LLMs*, ICML 2026. [Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf) · [Local manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf)

[§4, pp. 3–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=3) asks how to initialize a uniform grid when both its spacing and its offset are free. For each trial scale, NeUQI first locates a promising offset using a simplified clipping loss and then minimizes the actual rounding loss nearby. A second search refines the scale. These parameters stay fixed while a separate column-wise algorithm rounds the weights and propagates error.

**Execution path.** The [example variables](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/README.md#L70-L78) and [NeUQI command](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/README.md#L101-L110) in [efsotr/NeUQI at `2331daf630daba35faff3df5f984ab6959b213b8`](https://github.com/efsotr/NeUQI/tree/2331daf630daba35faff3df5f984ab6959b213b8) select Llama-2-7B, four-bit weights, groups of 128 and bfloat16 model execution. The local checkout is `ptq/codebases/git-clones/efsotr/NeUQI/2331daf630daba35faff3df5f984ab6959b213b8`.

[README.md, L104–L109](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/README.md#L104-L109) · commit `2331daf630daba35faff3df5f984ab6959b213b8`

```bash
python quant_model_sequential.py \
  --model_path $model --dataset c4 --test_dataset c4,wikitext2 \
  --batch_size 4 --dtype bfloat16 --nbits $nbits --group_size $group_size \
  --method LDLQ --enable_H_reorder True --enable_H_diag_weight True \
  --param_init_method_diag grid2_s_best_zp \
  --result_dir ./result --log_dir ./log --save_dir ./quantized_model
```

The [method registry](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L466-L470) selects the rounding algorithm. The initializer is controlled separately by [`param_init_method_diag`](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/arguments.py#L9-L13). The [integer comparison](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/README.md#L112-L120) uses `grid_s_zp`, whereas `grid2_s_best_zp` activates the two-stage floating search.

## 1. Collect a fresh input Gram matrix for each projection family

**Main body.** [§4.1, Eq. (4), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=4) expresses the expected layer output error as a sum of quadratic forms in the row errors with $H=E[X^\top X]$. [§5.2, pp. 6–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=7) specifies 128 C4 examples of length 2,048 for Llama 2 and decreasing activation norm order.

**Released code.** [The parser defaults](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/arguments.py#L125-L138) match those dimensions. [The main routine](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant_model_sequential.py#L238-L252) loads [random windows from the first English C4 training shard](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/datautils.py#L72-L92) using [seed zero](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/datautils.py#L172-L180) and [the model tokenizer](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/datautils.py#L221-L234). It loads a model with FlashAttention 2 and disabled KV caching. [A first-block pre-hook](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant_model_sequential.py#L71-L94) records the input hidden states and forward arguments.

[quant_model_sequential.py, L100–L106](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant_model_sequential.py#L100-L106) · commit `2331daf630daba35faff3df5f984ab6959b213b8`

```python
        subset = [
            [(layer.self_attn.q_proj, "self_attn.q_proj"), (layer.self_attn.k_proj, "self_attn.k_proj"), (layer.self_attn.v_proj, "self_attn.v_proj")],
            [(layer.self_attn.o_proj, "self_attn.o_proj")],
            [(layer.mlp.gate_proj, "mlp.gate_proj"), (layer.mlp.up_proj, "mlp.up_proj")],
            [(layer.mlp.down_proj, "mlp.down_proj")]
        ]
        subset = subset[::-1]
```

[The loop pops from the end](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant_model_sequential.py#L108-L112), so the reverse preserves forward order. It installs one hook on the first module of each list, sharing the result among modules with the same input.

[quant_model_sequential.py, L113–L117](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant_model_sequential.py#L113-L117) · commit `2331daf630daba35faff3df5f984ab6959b213b8`

```python
                def accumulate_H(self, args, H_acc):
                    inp = cast(torch.Tensor, args[0])
                    inp = inp.view(-1, inp.size(-1)).float()
                    H_acc += inp.T @ inp
                    raise ValueError
```

[Each replay](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant_model_sequential.py#L119-L130) stops after reaching that input. The matrix product uses float32, the running sum uses float64, and division by the total number of tokens precedes conversion back to float32. [In-place replacement](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant_model_sequential.py#L158-L178) makes the next replay depend on the already quantized modules.

**Comparison.** This is sequential calibration even within one block, consistent with [Appendix D.2, p. 15](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=15). In particular, the down projection sees the effects of quantizing both gate and up. The per-projection Gram matrix is dense at this point.

## 2. Separate the diagonal initialization loss from the rounding order

**Main body.** [§4.2, Eq. (5), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=4) uses $\sum_i H_{ii}(\widehat w_i-w_i)^2$ for initialization. The diagonal removes cross terms but all entries in a group still share one scale and one zero-point.

**Released code.** [LDLQ construction](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L385-L411) adds one percent of the mean diagonal to every diagonal entry before initialization and may add further damping on failed factorization. It stores the descending diagonal permutation and the original group ID for every reordered column.

[quant.py, L397–L400](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L397-L400) · commit `2331daf630daba35faff3df5f984ab6959b213b8`

```python
        self.perm = self.H.diag().argsort(descending=True)
        self.invperm = self.perm.argsort()
        self.H_reorder = self.H[self.perm][:, self.perm]
        self.idx = (self.perm // group_size).tolist()
```

[The method call](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L259-L282) converts weights to float32 and passes the diagonal of this damped matrix into the initializer. [Grouping](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L66-L75) requires the input dimension to be divisible by the group size. Each output row is split into contiguous groups before any column reordering.

[quant.py, L77–L81](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L77-L81) · commit `2331daf630daba35faff3df5f984ab6959b213b8`

```python
        scale = (wmax - wmin) / self.max * self.quant_args.scale_clip_beta # (Out, Num Group, 1)
        scale[scale < 1e-9] = 1
        if H_diag is not None:
            H_diag = H_diag.view(1, num_groups, group_size)
            H_diag /= H_diag.sum(dim=-1, keepdim=True)
```

**Comparison.** Group normalization rescales the objective by a positive constant shared by all grid choices in that group. Damping, by contrast, changes the relative weights of channels. A column's group remains determined by its original position during later ordered rounding. The scale search starts from the min–max span divided by 15, with [the clipping multiplier forced to one](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/arguments.py#L31-L41) for grid search and a fallback of one for a tiny span.

## 3. Minimize a two-transition surrogate for a fixed scale

**Main body.** [Eqs. (6)–(7) and Algorithm 1, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=4) partition the zero-point axis at every code transition. Each sample contributes $2^k-1$ events. [Eq. (8), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=5) replaces the interior rounding error by its upper bound of $1/4$ in normalized squared units, leaving two clipping transitions per sample.

**Released code.** The sign convention matters. For $x=w/s$, the paper rounds $x+z$. The initializer uses $x-u$ with $u=-z$.

[quant.py, L34–L35](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L34-L35) · commit `2331daf630daba35faff3df5f984ab6959b213b8`

```python
def quant(w: Tensor, scale: Tensor, zero_point: Tensor, clamp_min: int, clamp_max: int):
    return (torch.clamp(torch.round(w / scale - zero_point), clamp_min, clamp_max) + zero_point) * scale
```

[The solver](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/find_zeropoint.py#L6-L15) broadcasts the already normalized group weights. With $P=2^k$, increasing $u$ takes a sample from the high-code tail through the constant middle to the low-code tail. The two change points are $x-P+1/2$ and $x+1/2$.

[find_zeropoint.py, L16–L27](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/find_zeropoint.py#L16-L27) · commit `2331daf630daba35faff3df5f984ab6959b213b8`

```python
    events_R2M = torch.stack([
        - weight,
        - weight * (x - powern + 1),
        - weight * ((x - powern + 1) ** 2 - 0.25),
        x - powern + 0.5
    ])
    events_M2L = torch.stack([
        weight,
        weight * x,
        weight * (x ** 2 - 0.25),
        x + 0.5
    ])
```

[Initial coefficients](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/find_zeropoint.py#L28-L33) describe the high-code tail. Each event adds changes to the coefficients of $a u^2-2bu+c$, together with the event coordinate. [Sorting and prefix sums](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/find_zeropoint.py#L35-L40) reconstruct all intervals in parallel.

[find_zeropoint.py, L41–L44](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/find_zeropoint.py#L41-L44) · commit `2331daf630daba35faff3df5f984ab6959b213b8`

```python
    alpha0[alpha0 == 0] = 1
    z_scope_best = torch.clamp(alpha1 / alpha0, z_left, z_right)
    obj = alpha0 * z_scope_best ** 2 - 2 * alpha1 * z_scope_best + alpha2
    z_best = z_scope_best.gather(dim=-1, index=obj.argmin(dim=-1, keepdim=True))
```

**Comparison.** Clamping the stationary point $b/a$ to each interval and comparing objectives implements the sweep in Algorithm 1. The source substitutes one for exactly zero curvature before both division and scoring. A genuinely flat interval has constant loss, so this guard can change its score. The first sweep supplies a search center, with no global optimality guarantee for the original rounding loss.


## 4. Restore exact rounding transitions near the center

**Main body.** [§4.2.1, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=5) assumes the useful optimum lies within one unit of the surrogate solution. A two-unit window contains at most two relevant transitions per sample under the paper's half-open convention. [Appendix C, Algorithm 4, p. 14](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=14) spells out the event updates.

**Released code.** The code initializes the true residual at the left endpoint in its own offset coordinates.

[find_zeropoint.py, L46–L51](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/find_zeropoint.py#L46-L51) · commit `2331daf630daba35faff3df5f984ab6959b213b8`

```python
    z_scope_left = z_best - 1
    z_scope_right = z_best + 1

    x_add_half = x + 0.5
    x_add_half_left_dis = torch.floor(x_add_half - z_scope_left)
    x_round = x - torch.clamp(x_add_half_left_dis, 0, powern - 1)
```

[The next two event arrays](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/find_zeropoint.py#L52-L73) hold the first candidate crossing and the next one a unit later. Masks zero the coefficient increments for transitions outside the code range or past the right endpoint. [An extra endpoint](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/find_zeropoint.py#L75-L82) closes the search and the solver uses a stable sort to preserve event order at ties.

[find_zeropoint.py, L84–L90](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/find_zeropoint.py#L84-L90) · commit `2331daf630daba35faff3df5f984ab6959b213b8`

```python
    alpha1, alpha2 = events[0][..., :-1], events[1][..., :-1]
    z_scope_best = torch.clamp(alpha1, z_left, z_right)
    obj = (z_scope_best - alpha1) ** 2 + (alpha2 - alpha1 * alpha1)
    obj_best, obj_idx_mn = obj.min(dim=-1, keepdim=True)
    z_best = z_scope_best.gather(dim=-1, index=obj_idx_mn)

    return z_best, obj_best
```

**Comparison.** For a fixed code assignment the normalized weights sum to one, so the quadratic coefficient is one. The unconstrained minimizer is `alpha1` and the objective is evaluated in completed-square form. Both passes sort a number of events linear in group width. The refinement minimizes over the retained local intervals, subject to numerical precision. It does not test distant rounding patterns.

## 5. Repeat the zero-point solve at 96 trial scales

**Main body.** [§4.2.2, Eq. (9), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=5) defines a grid up to $s_{\max}=(\max w-\min w)/(2^k-1)$. [§5.2, p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=7) uses $T=2048$ and $T_c=64$.

**Released code.** [The active branch](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L133-L145) starts a best-loss, scale and offset tensor with one slot per output row and group. With [the defaults](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/arguments.py#L31-L37), the first pass tries $i\,s_{\max}/64$ for $i=1,\ldots,64$.

[quant.py, L147–L154](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L147-L154) · commit `2331daf630daba35faff3df5f984ab6959b213b8`

```python
            for i in loop_wraper(range_list):
                scale_ex = scale * i # (Out, Num group, 1)
                zero_point, obj = find_zp_matrix_fast(w / scale_ex, 2 ** self.nbits, H_diag, norm_weight=False) # (Out, Num Group, 1)
                obj *= scale_ex.square()
                update_mask = obj < obj_best
                obj_best = torch.minimum(obj_best, obj)
                zero_point_best[update_mask] = zero_point[update_mask]
                scale_best[update_mask] = scale_ex[update_mask]
```

Multiplying the normalized objective by the candidate scale squared returns it to weight units. Omitting this step would compare errors measured on different grids. [The refinement range](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L156-L160) spans offsets $-16,\ldots,16$ in units of $s_{\max}/2048$ around each group's own coarse winner.

[quant.py, L161–L166](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L161-L166) · commit `2331daf630daba35faff3df5f984ab6959b213b8`

```python
            for i in loop_wraper(range_list):
                if i == 0:
                    continue
                scale_ex = scale_mid + scale * i # (Out, Num group, 1)
                zero_point, obj = find_zp_matrix_fast(w / scale_ex, 2 ** self.nbits, H_diag, norm_weight=False) # (Out, Num Group, 1)
                obj *= scale_ex.square()
```

[The strict comparison](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L167-L173) keeps the earlier candidate on a tie. [Final parameters](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L197-L202) retain a floating offset.

**Comparison.** There are 64 coarse trials and 32 additional trials. The fine window has no explicit upper clamp. If the coarsest winner equals $s_{\max}$, the largest tested scale is $1.0078125\,s_{\max}$, slightly outside Eq. (9). At the other extreme the first coarse scale is $32/2048$ of the span-based upper bound, so the smallest scale ever tested by refinement is $16/2048$ of that bound. The [single-stage floating branch](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L108-L131) searches the entire scale grid, while [the integer branch](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L83-L106) [enumerates integer offsets](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/find_zeropoint.py#L93-L102).

## 6. Round with full-matrix feedback while preserving the chosen grids

**Main body.** [§5.2, p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=7) describes GPTQ with columns ordered by decreasing activation norm. The initializer in Eq. (5) is only the diagonal part of the pipeline.

**Released code.** [The README](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/README.md#L80-L87) describes LDLQ as the preferred GPTQ-equivalent route. The NeUQI command selects the [LDLQ forward](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L413-L416). Its triangular feedback matrix comes from the reordered dense Hessian.

[quant.py, L368–L373](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L368-L373) · commit `2331daf630daba35faff3df5f984ab6959b213b8`

```python
def LDL_decompose(H: Tensor, dtype: torch.dtype = torch.float):
    U = cast(Tensor, torch.linalg.cholesky(H.flip([0, 1]))).flip([0, 1])
    D = U.diag()
    U.div_(D).fill_diagonal_(0)
    D = D ** 2
    return U.T.to(dtype).contiguous(), D.to(dtype)
```

[Reordered columns](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L318-L323) are transposed into the leading dimension and processed in blocks of 32. The first product accumulates the contribution from all preceding blocks. The inner expression adds the already rounded part of the current block.

[quant.py, L324–L330](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L324-L330) · commit `2331daf630daba35faff3df5f984ab6959b213b8`

```python
    for s in range(0, W.size(0), B):
        e = min(s + B, W.size(0))
        torch.mm(L[s: e, :s], W[:s] - W_hat[:s], out=Dt[:e - s])
        for i in range(s, e):
            W_hat[i] = quantizer.quant((W[i] +
                                        Dt[i - s] +
                                        L[i, s : i] @ (W[s : i] - W_hat[s : i])).view(-1, 1), idx[i], round_method == "random").view(-1)
```

[The group lookup](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L204-L216) uses the previously selected scale and offset. [The inverse permutation](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L332-L335) restores original storage order.

**Comparison.** The release implements the paper's ordered feedback stage through a reversed Cholesky factorization. It has a [separate GPTQ factorization](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L376-L383), which this command bypasses. The post-rounding [full quadratic and diagonal diagnostics](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L233-L245) compare the final weights against the originals. The earlier `aux_quant_loss` instead sums normalized group objectives before feedback, so these diagnostics need not agree.


## 7. Pack integer codes and recover the paper's sign convention

**Main body.** [The motivation on p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=3) removes the unsigned-integer constraint on the zero-point. The weights still occupy low-bit codes. [§5.1, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=6) evaluates perplexity and zero-shot tasks.

**Released code.** The [integer encoder](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L218-L223) reapplies the fixed grid to the final reconstructed weight. The serialization boundary flips the internal offset's sign.

[quant.py, L284–L288](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant.py#L284-L288) · commit `2331daf630daba35faff3df5f984ab6959b213b8`

```python
        quantized_linear_param = {
            "scale": self.quantizer.scale.squeeze(-1),
            "zero": self.quantizer.zero_point.squeeze(-1).neg(),
            "qweight": pack(self.quantizer.quant_int(W_hat).clamp(0, 2 ** self.quant_args.nbits - 1).to(torch.uint8), self.quant_args.nbits)
        }
```

[The four-bit packer](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/optimized_module/src/optimized_module/ops/quantize/utils_quantize.py#L5-L19) puts the even column in the low nibble and the odd column in the high nibble. [Parameter allocation](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/optimized_module/src/optimized_module/ops/quantize/quant_linear.py#L75-L91) uses a frozen uint8 payload. [Loading the result](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant_model_sequential.py#L158-L169) places scale and zero-point into parameters of the requested bfloat16 model dtype. The local search itself had used float32.

[optimized_module/src/optimized_module/ops/quantize/utils_quantize.py, L47–L48](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/optimized_module/src/optimized_module/ops/quantize/utils_quantize.py#L47-L48) · commit `2331daf630daba35faff3df5f984ab6959b213b8`

```python
def dequantize(dex, scale, zero):
    return ((dex.view(*scale.shape, -1) - zero.unsqueeze(-1)) * scale.unsqueeze(-1)).view(dex.shape)
```

Thus decoding $(q-z)s$ uses the saved $z=-u$, consistent with the initializer's $(q+u)s$. At four bits and group size 128, the two bfloat16 grid parameters add $32/128=0.25$ bits per weight for these projections, before other model parameters or file metadata.

[optimized_module/src/optimized_module/ops/quantize/quant_linear.py, L9–L15](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/optimized_module/src/optimized_module/ops/quantize/quant_linear.py#L9-L15) · commit `2331daf630daba35faff3df5f984ab6959b213b8`

```python
def quantized_linear_fwd(x, qweight, scale, zero, bias, bits, outlier_weight, outlier_weight_indices):
    w = dequantize(unpack(qweight, bits), scale, zero) 
    if outlier_weight_indices is not None:
        outlier_weight = torch.sparse_coo_tensor(outlier_weight_indices, outlier_weight, w.size())
    if outlier_weight is not None:
        w = w + outlier_weight
    return F.linear(x, w, bias)
```

[The model configuration](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/arguments.py#L43-L48) records `my_quant` and [the driver](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant_model_sequential.py#L252-L277) saves the model before compiling its layers and measuring [shifted-token perplexity](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/quant_model_sequential.py#L212-L235). [The separate harness entry](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/eval.py#L4-L11) imports [the vLLM registration](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/optimized_module/src/optimized_module/inject/inject_vllm_quant.py#L22-L32), whose [linear method](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/optimized_module/src/optimized_module/inject/inject_vllm_quant.py#L200-L213) calls the same unpack-and-dequantize forward. The repository [limits its deployment claims](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/README.md#L14-L20) to a validation implementation with single-GPU vLLM testing.

## 8. Keep lightweight distillation separate from initialization

**Main body.** [§5.1, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=6) compares final hidden states after excluding the embedding and output head from training. [§5.2, p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lin26l/lin26l.pdf#page=7) uses 256 C4 samples for one epoch.

**Released code.** The [separate README example](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/README.md#L127-L148) supplies those values to [the training launcher](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/llmtrainer/runs/quant_distill.sh#L13-L37). [The loader](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/llmtrainer/utils/utils_load_model.py#L87-L117) freezes the teacher and the student's input and output embeddings. [Default switches](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/llmtrainer/utils/arguments.py#L53-L61) leave scales and zero-points trainable.

[llmtrainer/utils/modeling_quant_distill.py, L14–L18](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/llmtrainer/utils/modeling_quant_distill.py#L14-L18) · commit `2331daf630daba35faff3df5f984ab6959b213b8`

```python
            if labels is None:
                hidden_states = model(input_ids, need_logits=False, **kwargs).logits
                torch.cuda.empty_cache()
                qhidden_states = fn(input_ids, need_logits=False, **kwargs).logits
                return (hidden_states - qhidden_states).square().mean()
```

The [patched forward](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/optimized_module/src/optimized_module/inject/inject_causal_forward.py#L45-L63) puts the hidden states in the `logits` field when the head is skipped. The loss therefore compares hidden states as specified. This is a separate training run. Its example checkpoint name, like the [evaluation example](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/README.md#L154-L164), names two-bit LDLQ and omits [the NeUQI grid suffix](https://github.com/efsotr/NeUQI/blob/2331daf630daba35faff3df5f984ab6959b213b8/arguments.py#L83-L100). Those literal paths do not point to the four-bit model traced above.

**Scope.** The static trace covers group-wise NeUQI with LDLQ and the related evaluation and distillation entry points. No model, numerical search, training job or inference backend was executed.
