# 216 · E-PMQ: Expert-Guided Post-Merge Quantization with Merged-Weight Anchoring

[ICLR 2027 manuscript](https://openreview.net/pdf?id=aDeYmEcvv2) · [Local manuscript text](https://openreview.net/pdf?id=aDeYmEcvv2) · [wwjzhy/E-PMQ at `d384068d50237928c04a8d7ee837740296f54b6a`](https://github.com/wwjzhy/E-PMQ/tree/d384068d50237928c04a8d7ee837740296f54b6a)

## Which output should a merged model reproduce?

A merged weight can already differ from the task specialist's weight before quantization. On shared inputs, the discrepancy $QX-W_iX$ splits into $(Q-W_m)X+(W_m-W_i)X$. The first term is visible to a conventional quantizer that reconstructs the merged model. The second term describes the change introduced by merging. [Sections 3–4.1, p. 4](https://openreview.net/pdf?id=aDeYmEcvv2#page=4) use the specialists to supply information about this second term during calibration.

The proposed fit has two competing requirements. On each specialist's calibration examples the low-bit layer should approximate the specialist's linear response. At the same time its weights should stay near those of the merged layer. [Sections 4.2–4.4, p. 5](https://openreview.net/pdf?id=aDeYmEcvv2#page=5) make the first requirement an output discrepancy and the second a penalty on the weights themselves. Applying the second penalty to outputs instead would weaken it in poorly observed input directions.

The comparison below follows the causal language model release. The repository also has separate CLIP and T5 drivers ([README.md L130–136](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/README.md#L130-L136)). The calibration data and storage conclusions here concern the LLM exporter.

## Resolve the launcher's parameters

The E-PMQ command sources a registry and resolves the merged checkpoints at [LLM/scripts/run_llm_quant_eval.sh L12–29](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/scripts/run_llm_quant_eval.sh#L12-L29). Without environment overrides the following values supply the arguments.

[LLM/scripts/experiment_registry_llm.sh L53–64](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/scripts/experiment_registry_llm.sh#L53-L64)

```bash
QUANT_BITS_VALUES=(4)
N_CALIBRATIONS=(256)
GROUP_SIZE_DEFAULT=32
CALIB_BATCH_SIZE_DEFAULT=4
MAX_LENGTH_DEFAULT=512
AWQ_N_GRID_DEFAULT=10
SAVE_DTYPE_DEFAULT=bf16

EPMQ_EXPERT_TASKS=(instruction coding math multilingual)
EPMQ_ALPHAS=(1)
EPMQ_BETAS=(1)
EPMQ_EXPERT_MODEL_TEMPLATE_DEFAULT="${LLM_MERGEBENCH_ROOT}/{family}_{task}"
```

The shell expands this grid at [LLM/scripts/run_llm_quant_eval.sh L31–44](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/scripts/run_llm_quant_eval.sh#L31-L44) and [LLM/scripts/run_llm_quant_eval.sh L71–75](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/scripts/run_llm_quant_eval.sh#L71-L75). Its command explicitly forwards the group size, number of examples, batch size, sequence limit and both objective parameters.

[LLM/scripts/run_llm_quant_eval.sh L82–91](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/scripts/run_llm_quant_eval.sh#L82-L91)

```bash
                        --method epmq
                        --bits "${bits}"
                        --group_size "${GROUP_SIZE}"
                        --n_calibration "${ncal}"
                        --calib_batch_size "${CALIB_BATCH_SIZE}"
                        --max_length "${MAX_LENGTH}"
                        --alpha "${alpha}"
                        --beta "${beta}"
                        --tasks "${TASKS[@]}"
                        --expert_model_template "${EXPERT_MODEL_TEMPLATE}"
```

The standalone example agrees on four bits, groups of 32 and both coefficients set to one ([LLM/README.md L60–65](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/README.md#L60-L65)). Invoking the parser without these overrides would give a group size of 128 and an anchor multiplier of 0.01 ([LLM/llm_quant_export.py L78–88](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_export.py#L78-L88)). Those two runs would differ in both the allowed representation and the continuous solution before rounding. The specialist paths come from the model family and task names unless explicit checkpoint arguments are supplied ([LLM/llm_quant_export.py L125–145](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_export.py#L125-L145)).

## Which examples does each specialist see?

[Section 4.1, p. 4](https://openreview.net/pdf?id=aDeYmEcvv2#page=4) defines the input for expert $i$ by passing that expert's calibration subset through the partially quantized merged model. [Section 5.1, p. 6](https://openreview.net/pdf?id=aDeYmEcvv2#page=6) specifies 256 samples per expert for Llama. The released entry point constructs a single list before resolving the experts.

[LLM/llm_quant_export.py L386–393](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_export.py#L386-L393)

```python
    texts = read_calibration_texts(args.calibration_file, args.tasks, args.n_calibration)
    batches = build_calibration_batches(
        tokenizer,
        texts=texts,
        batch_size=args.calib_batch_size,
        max_length=args.max_length,
    )
    experts = resolve_experts(args)
```

The parser allows a text or JSONL file ([LLM/llm_quant_export.py L100–105](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_export.py#L100-L105), [LLM/llm_quant_export.py L147–162](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_export.py#L147-L162)). The illustrated shell command supplies no such file ([LLM/scripts/run_llm_quant_eval.sh L78–95](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/scripts/run_llm_quant_eval.sh#L78-L95)). The fallback draws on three fixed prompts in each of four task categories ([LLM/llm_quant_export.py L36–58](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_export.py#L36-L58)).

[LLM/llm_quant_export.py L164–169](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_export.py#L164-L169)

```python
    if not texts:
        for task in tasks:
            texts.extend(DEFAULT_PROMPTS.get(task, [f"Provide a high quality response for {task}."]))
    while len(texts) < n_calibration:
        texts.extend(texts)
    return texts[:n_calibration]
```

Self-extension doubles the list in its existing order. Truncating to 256 gives 21 full repetitions of the twelve prompts followed by the first four prompts. Each of those four strings occurs 22 times and the other eight occur 21 times. With the selected batch size this creates 64 batches. The arithmetic concerns text entries before tokenization. The count gives no evidence of 256 distinct examples for a task.

[LLM/llm_quant_export.py L294–305](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_export.py#L294-L305)

```python
        for expert_name, expert_path in experts:
            print(f"  collecting {target.name} with expert {expert_name}: {expert_path}")
            expert = load_causal_lm(expert_path, args).to(args.device)
            try:
                h_task, rhs_task, n_rows = collect_epmq_terms(
                    model_q,
                    expert,
                    target.name,
                    batches,
                    device=args.device,
                    beta=beta,
                )
```

The inner call receives the same `batches` object for every specialist. Even an explicit file would feed that common list unless the caller or collection loop were changed. The specialist weight can still change the target. The distribution of examples in this path is shared. The layer loop loads each specialist in turn and releases it after collection ([LLM/llm_quant_export.py L306–314](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_export.py#L306-L314)). Repeating that work at each target trades additional model loads for keeping fewer teachers resident together.

## Reconstruct the two sufficient statistics

The driver clones a floating-point merged model, enumerates linear modules by registration order and normally excludes `lm_head` ([LLM/llm_quant_export.py L283–290](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_export.py#L283-L290), [LLM/llm_quant_core.py L17–25](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_core.py#L17-L25)). That is an implementation of the paper's forward ordering when the model registers its modules in computation order. No graph analysis sorts the targets. Each pass looks up the current layer by name and hooks its input on both models.

[LLM/llm_quant_core.py L268–275](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_core.py#L268-L275)

```python
        def hook_q(_module: nn.Module, inputs: tuple[torch.Tensor, ...], _output: torch.Tensor) -> None:
            xq_bucket.append(inputs[0].detach().float().reshape(-1, inputs[0].shape[-1]).cpu())

        def hook_i(_module: nn.Module, inputs: tuple[torch.Tensor, ...], _output: torch.Tensor) -> None:
            xi_bucket.append(inputs[0].detach().float().reshape(-1, inputs[0].shape[-1]).cpu())

        hq = merged_layer.register_forward_hook(hook_q)
        hi = expert_layer.register_forward_hook(hook_i)
```

The tokenizer pads batches and truncates at the configured maximum ([LLM/llm_quant_export.py L179–191](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_export.py#L179-L191)). Both model calls receive the attention mask with caching disabled ([LLM/llm_quant_core.py L101–108](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_core.py#L101-L108), [LLM/llm_quant_core.py L276–282](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_core.py#L276-L282)). The hooks themselves flatten all leading dimensions. Where a layer retains padded positions, their input rows enter the statistics too. Passing a mask to attention alone does not remove such rows.

[LLM/llm_quant_core.py L293–301](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_core.py#L293-L301)

```python
        target = beta * x_q + (1.0 - beta) * x_i
        hessian += x_q.T @ x_q
        rhs += (x_q.T @ target) @ expert_layer.weight.detach().float().cpu().T
        n_rows += x_q.shape[0]

    if n_rows:
        hessian /= float(n_rows)
        rhs /= float(n_rows)
    return hessian, rhs, n_rows
```

Write $Z$ for the captured merged input in token rows and $E_i$ for the corresponding specialist input. For each nonempty specialist the code accumulates

$$
H_i=Z^\top Z/n_i,\qquad
B_i=Z^\top\bigl(\beta Z+(1-\beta)E_i\bigr)W_i^\top/n_i.
$$

The denominator counts captured rows. With $\beta=1$, $B_i=H_iW_i^\top$. This is the transpose convention for the expert target of [Eq. 10, p. 5](https://openreview.net/pdf?id=aDeYmEcvv2#page=5). The specialist's own hidden state drops out algebraically. Its forward pass is still executed and the shapes must match ([LLM/llm_quant_core.py L284–292](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_core.py#L284-L292)). Lowering the clamped coefficient interpolates the target input without changing the left-hand curvature.

The release divides *before* adding specialists, then adds the normalized matrices without another division ([LLM/llm_quant_export.py L310–317](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_export.py#L310-L317)). Equations 14–15 use sums of unnormalized products. With equal row counts the difference is a common multiplier, which cancels in the continuous solve when the anchor scales with the same energy and its floor is inactive. With unequal counts, a specialist with twice as many rows no longer receives twice the influence solely from that count.

## Solve the anchored problem

[LLM/llm_quant_core.py L311–321](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_core.py#L311-L321)

```python
    h = hessian.float()
    lam = max(float(alpha), 0.0) * float(h.diagonal().sum().item()) / max(h.shape[0], 1)
    lam = max(lam, 1e-8)
    eye = torch.eye(h.shape[0], dtype=h.dtype)
    h_reg = h + lam * eye
    b = rhs.float() + lam * merged_weight.detach().float().cpu().T
    try:
        w_eff_t = torch.linalg.solve(h_reg, b)
    except torch.linalg.LinAlgError:
        w_eff_t = torch.linalg.lstsq(h_reg, b).solution
    return w_eff_t.T.contiguous(), h_reg
```

Let $H=\sum_iH_i$ and $B=\sum_iB_i$. Equation 13 makes the anchor proportional to the mean diagonal of $H$. The normal equations in this orientation are

$$
(H+\lambda I)W_*^\top=B+\lambda W_m^\top.
$$

The release adds the anchor to both sides and returns the solution in ordinary output-by-input layout. Only a failed direct solve selects least squares. Clamping negative coefficients to zero and flooring the resulting penalty at $10^{-8}$ leaves a small regularizer even at zero requested strength. The continuous derivation is given separately in [Appendix D, pp. 17–18](https://openreview.net/pdf?id=aDeYmEcvv2#page=17).

A scalar example shows why the launcher's override matters. Take two specialists with normalized second moments of one, weights one and three, and a merged weight of zero. Then $H=2$ and $B=4$. The shell's $\alpha=1$ gives $\lambda=2$ and $W_*=1$. The parser's $\alpha=0.01$ gives $W_*=4/2.02$, about 1.98. These are inputs to discrete rounding.

## Where the discrete solution comes from

[Section 4.4, p. 5](https://openreview.net/pdf?id=aDeYmEcvv2#page=5) separates the objective from its solver. [Appendix C, Algorithm 1, p. 17](https://openreview.net/pdf?id=aDeYmEcvv2#page=17) explicitly installs the selected weight before the next fit. The exporter passes both the relaxed solution and regularized curvature into its GPTQ routine.

[LLM/llm_quant_export.py L318–330](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_export.py#L318-L330)

```python
        w_eff, h_reg = solve_epmq_weight(
            h_sum,
            rhs_sum,
            current.weight.detach().cpu(),
            alpha=args.alpha,
        )
        qweight, scales = gptq_quantize_weight_to_int(
            w_eff,
            h_reg,
            bits=args.bits,
            group_size=args.group_size,
        )
        assign_weight(current, dequantize_int_weight(qweight, scales, group_size=args.group_size))
```

The routine uses 128-column processing blocks and a distinct 32-column quantization group in this example. It symmetrizes the matrix, handles inactive directions and adds another one percent of the mean diagonal ([LLM/llm_quant_core.py L153–176](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_core.py#L153-L176)). This numerical damping acts after solving for the center. It does not add another merged-weight term to the right-hand side.

[LLM/llm_quant_core.py L178–184](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_core.py#L178-L184)

```python
    eye = torch.eye(cols, dtype=h.dtype)
    try:
        hinv = torch.linalg.cholesky(h + 1e-5 * eye)
        hinv = torch.cholesky_inverse(hinv)
        hinv = torch.linalg.cholesky(hinv, upper=True)
    except torch.linalg.LinAlgError:
        hinv = torch.linalg.pinv(h)
```

The normal branch obtains an upper Cholesky factor of the inverse after adding jitter. The fallback supplies a pseudoinverse directly. Its entries generally differ from those of an inverse factor, so the following error feedback can change.

[LLM/llm_quant_core.py L193–203](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_core.py#L193-L203)

```python
            col_idx = col_start + j
            group_idx = col_idx // group_size
            if col_idx == group_idx * group_size:
                group_end = min((group_idx + 1) * group_size, cols)
                scales[:, group_idx] = (
                    w[:, col_idx:group_end].abs().amax(dim=1).clamp(min=1e-8) / qmax
                )
            scale = scales[:, group_idx]
            q_col = torch.clamp(torch.round(w_block[:, j] / scale), qmin, qmax)
            deq_col = q_col * scale
            qweight[:, col_idx] = q_col.to(torch.int16)
```

A four-bit group uses maximum absolute value divided by seven, with codes clipped to the interval from −8 to 7. The scale reads from `w`. Within a processing block the compensated columns live in its clone `w_block` ([LLM/llm_quant_core.py L186–190](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_core.py#L186-L190)). Thus a later group can get a scale from columns before the current block's corrections even though it rounds corrected values. Each column error is divided by the factor diagonal, propagated within the block and then applied to subsequent blocks ([LLM/llm_quant_core.py L205–210](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_core.py#L205-L210)).

The temporary integer array has dtype int16. The exporter immediately decodes it by group ([LLM/llm_quant_core.py L71–84](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_core.py#L71-L84)) and copies the reconstructed values into the current linear weight ([LLM/llm_quant_core.py L97–98](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_core.py#L97-L98)). Subsequent passes see that updated model. The final conversion and save at [LLM/llm_quant_export.py L427–430](https://github.com/wwjzhy/E-PMQ/blob/d384068d50237928c04a8d7ee837740296f54b6a/LLM/llm_quant_export.py#L427-L430) write a dense BF16 checkpoint by default. The specialist models and curvature matrices have served their calibration purpose. This path verifies low-bit value selection and dense serialization, leaving a packed deployment implementation unverified.
