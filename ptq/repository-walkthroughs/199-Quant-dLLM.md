# Quant-dLLM | What does the two-bit budget count?

**Tianao Zhang, Zhiteng Li, Xianglong Yan, Haotong Qin, Yong Guo and Yulun Zhang.** *Quant-dLLM: Post-Training Extreme Low-Bit Quantization for Diffusion Large Language Models*, ICLR 2026. [Paper](https://openreview.net/pdf?id=HD7tuVakmR) · [Archived text](https://openreview.net/pdf?id=HD7tuVakmR) · [Pinned source](https://github.com/ZTA2785/Quant-dLLM/tree/c16d2deec26644e68f52a94aa77685c9f418bc5c)

A projection with 4,096 input channels has 32 blocks at width 128. Quant-dLLM can spend three binary components on one of those blocks by reducing another to a single component. The mean stays at two. Which block receives the extra component depends on the visibility of the calibration tokens, the order in which projections run and the particular diagonal extracted from a matrix inverse. The released evaluator ultimately reads dense weights reconstructed from those components.

**Source boundary.** The checkout is `ptq/codebases/git-clones/ZTA2785/Quant-dLLM/c16d2deec26644e68f52a94aa77685c9f418bc5c` at commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`. The trace follows the documented `llada-base` command through calibration, allocation, fitting, saving and the Table 1 evaluation adapter. Dream provides a useful comparison because it changes the calibration seed, reallocation ratio and order in which the projections are fitted.

## 1. Separate the token masks from the weight masks

**Main body.** Section 4.1 ([p. 7](https://openreview.net/pdf?id=HD7tuVakmR#page=7)) specifies 128 C4 sequences, 4,096 tokens per sequence and groups of 128. The release instructions ([README.md, L134–L152](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/README.md#L134-L152)) lead to two sets of arguments, one for LLaDA and one shared by the families.

[run.sh, L18–L22](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run.sh#L18-L22) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```bash
  llada|llada-base)
    RUNNER="${SCRIPT_DIR}/run_arb_llada.py"
    MODEL_PATH="${MODEL_ROOT}/LLaDA-8B-Base"
    EXTRA_ARGS=(--disable_mask --no_mask_order 2 --slim --abmp_ratio 0.05)
    ;;
```

[run.sh, L53–L56](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run.sh#L53-L56) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```bash
"${PYTHON}" "${RUNNER}" "${MODEL_PATH}" c4 arb-rc \
  --blocksize 128 --salient_metric hessian --device "${DEVICE}" \
  --save --num_p 1 --order2_group --mcs_prefix_ratio 0.25 \
  "${EXTRA_ARGS[@]}" "$@"
```

The apparent conflict between `--disable_mask` and Masked Calibration Simulation (MCS) disappears at the call sites. The flag skips the legacy partition of weights into several masks with different orders ([bigptq_arb.py, L206–L225](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/bigptq_arb.py#L206-L225), [bigptq_arb.py, L294–L313](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/bigptq_arb.py#L294-L313)). MCS still replaces input tokens, and the any-order quantizer still computes a per-weight importance mask. The launcher leaves GPTQ compensation enabled and GPTAQ disabled ([run_arb_llada.py, L354–L389](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_llada.py#L354-L389)). It ties the quantizer group size to the block width ([run_arb_llada.py, L410–L415](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_llada.py#L410-L415)).

The calibration loader reuses a cache keyed by dataset, count, data seed, length and model basename. On a miss it draws windows from sufficiently long documents, using a local dataset or the first English C4 shard ([datautils.py, L76–L114](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/datautils.py#L76-L114), [datautils.py, L124–L147](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/datautils.py#L124-L147)). The cache precedes MCS. The LLaDA runner starts with data seed 0 and separate mask seed 0 ([run_arb_llada.py, L309–L329](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_llada.py#L309-L329)). Its sequence length comes from `max_position_embeddings` with a 4,096 fallback, overridden by `n_positions` if present. Dream sets 4,096 directly and the launcher selects mask seed 100 ([run_arb_llada.py, L49–L57](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_llada.py#L49-L57), [run_arb_dream.py, L49–L55](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_dream.py#L49-L55), [run.sh, L33–L41](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run.sh#L33-L41)).

## 2. Count how many noisy views enter the model

**Main body.** Algorithm 1 in Section 3.2 ([p. 4](https://openreview.net/pdf?id=HD7tuVakmR#page=4)) nests a timestep loop inside the sequence loop. A prefix of length ⌊γL⌋ stays visible. A Bernoulli draw with visibility α(t) controls each remaining token. The release pairs the sequence index with one timestep.

[run_arb_llada.py, L109–L117](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_llada.py#L109-L117) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```python
            noisy_batch, _ = apply_mcs(
                batch_input,
                mask_id,
                sample_index=sample_index,
                num_samples=args.nsamples,
                prefix_ratio=args.mcs_prefix_ratio,
                seed=args.seed_x,
            )
            model(noisy_batch)
```

[utils/mcs.py, L10–L12](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/utils/mcs.py#L10-L12) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```python
    if not 0 <= sample_index < num_samples:
        raise ValueError("sample_index must be in [0, num_samples)")
    return (sample_index + 1) / num_samples
```

[utils/mcs.py, L48–L50](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/utils/mcs.py#L48-L50) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```python
    mask = random_values < timestep
    mask[:, :prefix_length] = False
    noisy_batch = torch.where(mask, mask_id, batch)
```

The helper requires a batch of one, takes the floor of the prefix length and seeds the generator with `seed + sample_index` ([utils/mcs.py, L29–L46](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/utils/mcs.py#L29-L46)). Visibility is `1 − t` on the suffix. At the stated length 1,024 tokens stay visible and the last sample loses all 3,072 suffix tokens. Averaging the grid `1/128, …, 128/128` gives an expected 1,548 hidden positions per sequence. There are 128 views in the calibration pass. A literal nested pass over 128 documents and the same 128 timesteps would supply 16,384 views. Varying sample count in this release changes both the document count and the time grid.

The model supplies the mask ID, with fallbacks 126336 for LLaDA and 151666 for Dream ([run_arb_llada.py, L70–L87](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_llada.py#L70-L87), [run_arb_dream.py, L67–L75](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_dream.py#L67-L75)). A temporary first block captures each noisy input and raises an exception to stop the forward pass ([run_arb_llada.py, L95–L120](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_llada.py#L95-L120)). The helper tests encode the grid, determinism, prefix and batch-size restrictions ([tests/test_mcs.py, L13–L43](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/tests/test_mcs.py#L13-L43)).

## 3. Identify the activations behind each score

**Main body.** Equation (4) in Section 3.3 ([p. 5](https://openreview.net/pdf?id=HD7tuVakmR#page=5)) weights output error by a second moment of masked activations. Section 3.5 ([p. 7](https://openreview.net/pdf?id=HD7tuVakmR#page=7)) describes a layer-wise pipeline. In the implementation a transformer block contains several separate calibration passes.

[run_arb_llada.py, L131–L139](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_llada.py#L131-L139) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```python
    sequential = [
        ["attn_out"],
        ["ff_out"],
        ["q_proj"],
        ["k_proj"],
        ["v_proj"],
        ["ff_proj"],
        ["up_proj"],
    ]
```

A reference pass caches full-precision projection inputs ([model_utils.py, L16–L29](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/model_utils.py#L16-L29), [run_arb_llada.py, L150–L184](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_llada.py#L150-L184)). For each projection the runner then hooks the current layer and replays the inputs propagated from earlier quantized layers ([run_arb_llada.py, L189–L211](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_llada.py#L189-L211)). In LLaDA, `attn_out` is fitted before any query, key or value weight changes. The following `ff_out` can see the effect of the new attention output. Dream groups K/V/Q first, then fits the attention output, up/gate and down projections in dependency order ([run_arb_dream.py, L122–L127](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_dream.py#L122-L127), [run_arb_dream.py, L195–L220](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_dream.py#L195-L220)). A final replay propagates the completed LLaDA block to the next one ([run_arb_llada.py, L256–L266](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_llada.py#L256-L266)).

[bigptq_arb.py, L62–L67](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/bigptq_arb.py#L62-L67) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```python
        self.H *= self.nsamples / (self.nsamples + tmp)
        if self.gptaq:
            self.dXXT *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())
```

The batch count is taken before the token axes are flattened ([bigptq_arb.py, L48–L61](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/bigptq_arb.py#L48-L61)). After N sequences, H is twice the sum of token outer products divided by N. It is uncentered and normalized by sequences. The separate cross term with full-precision inputs runs only for GPTAQ ([bigptq_arb.py, L68–L71](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/bigptq_arb.py#L68-L71)). The `arb-rc` path also skips the `arb-x` second-moment argument ([bigptq_arb.py, L197–L201](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/bigptq_arb.py#L197-L201)).

## 4. Rank blocks with a triangular factor

**Main body.** The definition preceding Equation (5) ([p. 5](https://openreview.net/pdf?id=HD7tuVakmR#page=5)) forms a vector d from the diagonal of a regularized inverse and scores each entry as `Wᵢⱼ²/dⱼ²`. Algorithm 3 and Equation (11) ([p. 6](https://openreview.net/pdf?id=HD7tuVakmR#page=6)) sum these scores by block, then move equal counts up and down one order.

[bigptq_arb.py, L90–L95](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/bigptq_arb.py#L90-L95) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```python
        damp = 0.01 * torch.mean(torch.diag(h))
        h[diag, diag] += damp
        h = torch.linalg.cholesky(h)
        h = torch.cholesky_inverse(h)
        h = torch.linalg.cholesky(h, upper=True)
        Hinv = h
```

[bigptq_arb.py, L101–L102](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/bigptq_arb.py#L101-L102) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```python
            block_value = w[:, st:ed] ** 2 / (torch.diag(Hinv[st:ed, st:ed]).reshape((1, -1))) ** 2
            self.block_salience.append(torch.sum(block_value).item())
```

Here `Hinv` is an upper triangular factor U satisfying `UᵀU = (H + damp I)⁻¹` after repair of zero diagonal entries ([bigptq_arb.py, L78–L102](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/bigptq_arb.py#L78-L102)). The code divides by `Uⱼⱼ²`. The corresponding diagonal of the inverse itself is the sum of squares of column j of U, and the paper squares that diagonal again. Even for a diagonal H, with regularized entry h, the code weights by h and a literal use of d weights by h². This can change rankings. The later compensation pass zeroes dead columns and recomputes the factor using the runtime dampening argument. The ranking pass hardcodes 1% of the mean diagonal, matching the default ([bigptq_arb.py, L149–L165](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/bigptq_arb.py#L149-L165), [run_arb_llada.py, L324–L329](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_llada.py#L324-L329)).

[utils/abmp.py, L17–L21](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/utils/abmp.py#L17-L21) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```python
    num_blocks = len(salience)
    orders = [base_order] * num_blocks
    reallocated = min(int(num_blocks * ratio), num_blocks // 2)
    if reallocated == 0:
        return orders
```

[utils/abmp.py, L23–L28](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/utils/abmp.py#L23-L28) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```python
    ranked = sorted(range(num_blocks), key=salience.__getitem__)
    for index in ranked[:reallocated]:
        orders[index] = base_order - 1
    for index in ranked[-reallocated:]:
        orders[index] = base_order + 1
    return orders
```

Allocation takes place separately for each projection, within a list of contiguous input-column blocks spanning all output rows ([bigptq_arb.py, L104–L127](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/bigptq_arb.py#L104-L127), [bigptq_arb.py, L175–L195](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/bigptq_arb.py#L175-L195)). Section 3.4 ([p. 7](https://openreview.net/pdf?id=HD7tuVakmR#page=7)) gives a 5% default. Dream uses 10%, consistent with the family-specific ablation in Table 2b ([p. 9](https://openreview.net/pdf?id=HD7tuVakmR#page=9)). The supplied cases allocate one block at each extreme out of 32 for LLaDA and two at each extreme out of 28 for Dream ([tests/test_abmp.py, L6–L17](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/tests/test_abmp.py#L6-L17)). The mean order is exactly two across blocks. Equal widths make that a mean of two signs per weight too. A short final block complicates the latter accounting, and neither count includes scales or order metadata.

## 5. Check which entries get extra weight

**Main body.** Equation (5) and Algorithm 2 ([p. 5](https://openreview.net/pdf?id=HD7tuVakmR#page=5)) use a three-standard-deviation criterion on importance. Equations (6)–(9) ([p. 6](https://openreview.net/pdf?id=HD7tuVakmR#page=6)) place Λ inside a squared norm. The release has two independent numerical controls for selection and weighting.

[bigptq_arb.py, L312–L313](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/bigptq_arb.py#L312-L313) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```python
                else:
                    q = self.braq_quantizer.quantize(W1, None, Hinv_diag=torch.diag(Hinv1),order=current_block_order, S=S)
```

[binary_arb.py, L1094–L1096](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/binary_arb.py#L1094-L1096) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```python
            elif order == 2:
                #w = high_order_residual_alternating_order2_rc_nomean(w, mask, order=order)
                w = high_order_residual_alternating_order2_rc_nomean_hessian(w, mask, Hinv_diag, order=2, iter=15, lambda_salience=3.0)
```

[binary_arb.py, L753–L753](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/binary_arb.py#L753-L753) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```python
def saliency_mask_from_hessian(x, Hinv_diag, threshold=2.0):
```

The order-two routine replaces the absent partition mask with an all-true tensor and calls the salience helper with its default threshold. It assigns 3 to the selected positions and 1 elsewhere ([binary_arb.py, L921–L930](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/binary_arb.py#L921-L930)). All three `arb-rc` orders request 15 iterations and a multiplier of 3 ([binary_arb.py, L1090–L1099](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/binary_arb.py#L1090-L1099)). The detection threshold is **2**, separate from that multiplier.

[binary_arb.py, L775–L780](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/binary_arb.py#L775-L780) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```python
    mean_sensitivity = torch.mean(sensitivity)
    std_sensitivity = torch.std(sensitivity)
    z_scores = (sensitivity - mean_sensitivity) / (std_sensitivity + 1e-12)
    
    # 3. 找出统计异常值
    outliers = sensitivity[torch.abs(z_scores) > threshold]
```

The helper uses the current block's squared weight divided by the squared triangular diagonal plus a small stabilizer. It then marks every score at or above the *smallest* detected outlier ([binary_arb.py, L770–L792](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/binary_arb.py#L770-L792)). For upper-tail detections alone this selects the high scores. A lower-tail detection could bring ordinary scores into the mask too. If there are no detections the extra weight vanishes.

## 6. Fit the signs and scales, then pass error to the next block

**Main body.** Equation (3) ([p. 4](https://openreview.net/pdf?id=HD7tuVakmR#page=4)) gives each binary component its own row and column scales. Section 3.3 ([p. 6](https://openreview.net/pdf?id=HD7tuVakmR#page=6)) describes greedy residual fitting and a minimum-error sign choice in Equation (10). The order-two routine initializes from the residual sign, the mean absolute value per row and the mean normalized magnitude per column ([binary_arb.py, L943–L956](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/binary_arb.py#L943-L956)). It then revisits both components. Each update subtracts the other component before fitting scales.

[binary_arb.py, L964–L965](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/binary_arb.py#L964-L965) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```python
        weighted_alpha_c_B_sq = alpha_c_B.pow(2) * error_weights
        alpha_list_r[0] = torch.sum(alpha_c_B * W_tilde * error_weights, dim=1) / (torch.sum(weighted_alpha_c_B_sq, dim=1) + 1e-8)
```

The column update and second component use the same convention ([binary_arb.py, L959–L979](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/binary_arb.py#L959-L979)). The code multiplies each least-squares term by `error_weights` once. A selected entry therefore contributes three times an ordinary squared error, whereas placing Λ = 3 inside the squared norm gives a coefficient of nine. The implemented objective corresponds to a norm multiplier of √3.

[binary_arb.py, L983–L987](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/binary_arb.py#L983-L987) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```python
        new_matrix_expanded = new_matrix.unsqueeze(-1)
        comb0 = alpha_list_r[0].reshape(-1, 1) @ alpha_list_c[0].reshape(1, -1)
        comb1 = alpha_list_r[1].reshape(-1, 1) @ alpha_list_c[1].reshape(1, -1)
        v = torch.stack([-comb0 - comb1, -comb0 + comb1, 
                    comb0 - comb1, comb0 + comb1], dim=2)
```

With those scales fixed, the routine compares the four joint sign combinations by weighted absolute distance and decodes the winning index ([binary_arb.py, L990–L1000](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/binary_arb.py#L990-L1000)). A common positive multiplier for all candidates at one entry leaves its winner unchanged. Importance changes the choice indirectly through the fitted scales. Order three compares eight combinations ([binary_arb.py, L887–L912](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/binary_arb.py#L887-L912)). Order one keeps the initial `torch.sign` result through the scale updates, including zero for an exactly zero input ([binary_arb.py, L1024–L1054](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/binary_arb.py#L1024-L1054)).

[bigptq_arb.py, L316–L320](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/bigptq_arb.py#L316-L320) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```python
                diff = W1 - q        # [oc, n_cols]
                d_vec = torch.diag(Hinv1).view(1, -1)  # [1, n_cols]
                Q1 = q
                Losses1 = (diff ** 2) / (d_vec ** 2)
                Err1 = diff / d_vec
```

[bigptq_arb.py, L326–L329](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/bigptq_arb.py#L326-L329) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```python
                if self.gptaq:
                    W[:, col_ed:] -= Err1.matmul(Hinv[col_st:col_ed, col_ed:]) - W1.matmul(P[col_st:col_ed, col_ed:])
                else:
                    W[:, col_ed:] -= Err1.matmul(Hinv[col_st:col_ed, col_ed:])
```

The active branch applies the correction to columns after the block. The block itself was fitted in one call ([bigptq_arb.py, L263–L269](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/bigptq_arb.py#L263-L269), [bigptq_arb.py, L312–L324](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/bigptq_arb.py#L312-L324)). This distinction also qualifies the description of a shared importance matrix in Section 3.5. Allocation scores come from the original projection. For a later block the importance mask is recomputed on weights already changed by earlier errors.

## 7. Separate reusing an allocation from loading a checkpoint

The runner exports two artifacts. One is an order dictionary intended to skip salience computation during a later quantization. The other contains the already fitted model. They behave differently.

[run_arb_llada.py, L227–L230](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_llada.py#L227-L230) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```python
            if args.slim:
                mixed_block_orders[i] = {}

            for name in gptq:
```

The reset occurs inside the projection-group loop ([run_arb_llada.py, L161–L170](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_llada.py#L161-L170)). The dictionary is populated after fitting each group and saved at the end ([run_arb_llada.py, L234–L254](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_llada.py#L234-L254), [run_arb_llada.py, L268–L277](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_llada.py#L268-L277)). With all groups enabled the last surviving LLaDA entry per transformer block is `up_proj`. Dream repeats the reset and finishes with `mlp.down_proj` ([run_arb_dream.py, L222–L249](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_dream.py#L222-L249)). The LLaDA order filename also omits the reallocation ratio.

[bigptq_arb.py, L112–L117](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/bigptq_arb.py#L112-L117) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```python
        if saved_block_orders is not None:
            return saved_block_orders

        num_blocks = (self.columns + blocksize - 1) // blocksize
        if not self.block_salience:
            return [no_mask_order] * num_blocks
```

When an existing order file is supplied, a successful load suppresses salience computation for every group ([run_arb_llada.py, L425–L438](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_llada.py#L425-L438), [run_arb_llada.py, L216–L218](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_llada.py#L216-L218)). Missing entries in that file leave `orders_to_use` unset. Those projections fall back to uniform order two. The reset affects reusing the plan and leaves the weights fitted in the original pass intact.

[bigptq_arb.py, L336–L340](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/bigptq_arb.py#L336-L340) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```python
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.layer.weight.data = W.reshape(self.layer.weight.shape).to(
            self.layer.weight.data.dtype
        )
```

The runner writes the reconstruction in the layer's original dtype and calls `save_pretrained` on a path ending in `.pt` ([run_arb_llada.py, L410–L415](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_llada.py#L410-L415), [run_arb_llada.py, L440–L456](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/run_arb_llada.py#L440-L456)). That path is a **directory**. The Table 1 launcher checks for it and also passes the original model location ([eval_table1.sh, L27–L31](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/eval_table1.sh#L27-L31), [eval_table1.sh, L58–L71](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/eval_table1.sh#L58-L71)). The evaluation patch uses that original source for configuration, model class and tokenizer ([patches/llada-eval-local-checkpoint.patch, L27–L34](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/patches/llada-eval-local-checkpoint.patch#L27-L34), [patches/llada-eval-local-checkpoint.patch, L55–L59](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/patches/llada-eval-local-checkpoint.patch#L55-L59)).

[patches/llada-eval-local-checkpoint.patch, L35–L40](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/patches/llada-eval-local-checkpoint.patch#L35-L40) · commit `c16d2deec26644e68f52a94aa77685c9f418bc5c`

```diff
+            self.model = model_class.from_pretrained(
+                model_path,
+                config=config,
+                torch_dtype=torch.bfloat16,
+                **model_kwargs,
+            )
```

The evaluator loads the reconstructed weights as BF16. For the general tasks in Sections 4.1–4.2 ([p. 7](https://openreview.net/pdf?id=HD7tuVakmR#page=7), Table 1 on [p. 8](https://openreview.net/pdf?id=HD7tuVakmR#page=8)), the script requests five shots for MMLU and WinoGrande and zero shots for PIQA, ARC-C/E and HellaSwag. On LLaDA these use `mc_num=128` with batch size eight. The separate zero-shot BBH branch specifies length, steps and block length of 1,024 with batch size one ([eval_table1.sh, L79–L96](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/eval_table1.sh#L79-L96), [eval_table1.sh, L106–L125](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/eval_table1.sh#L106-L125)). This is an accuracy evaluation path. It supplies no measurement of packed two-bit storage or binary inference throughput.

**Verification limits.** The comparison checks the pinned sources, supplied test expectations and manuscript. The counts are arithmetic consequences of the loops. The repository excludes weights, data, caches, logs and checkpoints ([README.md, L70–L71](https://github.com/ZTA2785/Quant-dLLM/blob/c16d2deec26644e68f52a94aa77685c9f418bc5c/README.md#L70-L71)). No downloaded code, remote model class, test suite or external evaluation harness was executed. The accuracy figures and actual checkpoint sizes remain unverified.
