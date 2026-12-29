# Weight averaging for PTQ | Which checkpoints enter the quantizer?

**Anonymous authors.** *Understanding the Weight Averaging Mechanism in LLM Training for Post-Training Quantization*, ICLR 2027 submission. [Manuscript](https://openreview.net/pdf?id=GYZUysAiKG) · [Local text](https://openreview.net/pdf?id=GYZUysAiKG)

An averaging kernel assigns a single coefficient to each checkpoint. Every floating-point tensor in a checkpoint gets the same coefficient. GPTQ and AWQ enter **after** averaging, so changing a coefficient changes both the weights to be quantized and the activations used for calibration.

**Execution path.** The [OPT-125M commands](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/README.md#L21-L53) use `MOFA-LAB/weight-averaging-for-ptq` at [commit `159bcbc809b2c2566983dc1d0e15d0a2a5876923`](https://github.com/MOFA-LAB/weight-averaging-for-ptq/tree/159bcbc809b2c2566983dc1d0e15d0a2a5876923). The local checkout is `ptq/codebases/git-clones/MOFA-LAB/weight-averaging-for-ptq/159bcbc809b2c2566983dc1d0e15d0a2a5876923`. Each excerpt quotes that revision. The `2b` suffix on the training configuration denotes two billion training tokens. The later PTQ sweep has three separate weight precisions.

## 1. Train a common prefix and branch from the same state

**Main body.** [§5, p. 8](https://openreview.net/pdf?id=GYZUysAiKG#page=8) trains OPT from scratch on FineWeb-Edu using AdamW. [Appendix C.1, pp. 43–44](https://openreview.net/pdf?id=GYZUysAiKG#page=43) specifies the learning rates and batch sizes.

**Released code.** [The launcher](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/launch.py#L54-L96) supports preparing the token cache alone, then launching distributed training. [The data and training configuration](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/configs/adamw_opt125m_2b.yaml#L16-L55) requests a shared cache of at least 20 billion training tokens, of which this model uses two billion. Four workers each take 64 sequences of length 512 with one accumulation step. [The model and AdamW builder](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/src/model.py#L8-L70) and [optimizer step](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/train.py#L218-L250) implement mixed BF16 forward passes, shifted next-token cross entropy, an adjustment for partial batches and gradient clipping at 0.5.

[configs/adamw_opt125m_2b.yaml, L57–L65](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/configs/adamw_opt125m_2b.yaml#L57-L65) · commit `159bcbc809b2c2566983dc1d0e15d0a2a5876923`

```yaml
post_fork:
  selected_branches: all
  checkpoint_snapshots: {interval: 500, keep_last: 10}
  stable:
    schedule: constant
  decay:
    branches:
      - {name: stable10_decay10_to_1pct, schedule: stable_then_cosine_decay, stable_ratio_after_fork: 0.0, decay_ratio: 0.10, final_lr_ratio: 0.01}
      - {name: stable10_decay10_to_zero, schedule: stable_then_cosine_decay, stable_ratio_after_fork: 0.0, decay_ratio: 0.10, final_lr_ratio: 0.0}
```

**Comparison.** [Block accounting](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/train.py#L64-L80) gives 3,906,250 sequences. [The phase planner](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/src/experiment_plan.py#L51-L84) rounds up to 15,259 updates, with 153 warmup and 13,581 constant-rate steps before the fork at 13,734. [Each fresh continuation](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/train.py#L663-L706) restores the same checkpoint, including optimizer and random state. Stable holds $10^{-3}$. [The two cosine schedules](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/src/experiment_plan.py#L155-L172) end at $10^{-5}$ and zero. They are comparison endpoints, outside the averaging window.

## 2. Convert optimizer step numbers to ages

**Main body.** [§3, pp. 3–4, Eq. (3)](https://openreview.net/pdf?id=GYZUysAiKG#page=4) uses age $d=0$ for the newest retained state. [§5, p. 8](https://openreview.net/pdf?id=GYZUysAiKG#page=8) retains ten states separated by 500 optimizer updates.

**Released code.** [The snapshot store](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/src/checkpoint_snapshots.py#L15-L31) counts backward from the final step. During [common training](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/train.py#L645-L659) all branch stores receive snapshots. The [averaging configuration](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/configs/opt125m_offline_averaging.yaml#L2-L13) selects the Stable directory. [Discovery](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/tools/build_weighted_endpoints.py#L149-L182) sorts the matched step numbers, takes the last ten and checks strict ordering and uniform spacing.

[tools/build_weighted_endpoints.py, L185–L187](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/tools/build_weighted_endpoints.py#L185-L187) · commit `159bcbc809b2c2566983dc1d0e15d0a2a5876923`

```python
def distances_from_latest(steps: Sequence[int], interval: int) -> list[float]:
    latest = int(steps[-1])
    return [(latest - int(step)) / float(interval) for step in steps]
```

**Comparison.** The file order runs from 10,759 to 15,259 in steps of 500, so the distance vector is $(9,8,\ldots,0)$. Six of the ten snapshots precede the fork. All ten belong to the trajectory that stays at the peak learning rate after warmup. A lag of one in the kernel means 500 optimizer updates here.

## 3. Compute the averaging coefficients without calibration data

**Main body.** [§4.1, Eq. (7), p. 5](https://openreview.net/pdf?id=GYZUysAiKG#page=5) measures mean age $m=\sum_d d w_d$ and retained noise factor $R=\sum_d w_d^2$. [Theorem 4.1, Eqs. (8)–(10)](https://openreview.net/pdf?id=GYZUysAiKG#page=5) minimizes $R+\lambda m^2$ on the probability simplex. [Table 1, p. 6](https://openreview.net/pdf?id=GYZUysAiKG#page=6) places uniform LAWA and linearly weighted WMA on that frontier.

**Released code.** [The reference kernels](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/tools/build_weighted_endpoints.py#L197-L204) return $1/10$ and $(1,\ldots,10)/55$ in file order. [The LNWA solver](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/tools/build_weighted_endpoints.py#L207-L247) starts with every checkpoint active. For a current set of size $q$, let $S_1$ and $S_2$ sum the ages and squared ages.

[tools/build_weighted_endpoints.py, L226–L236](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/tools/build_weighted_endpoints.py#L226-L236) · commit `159bcbc809b2c2566983dc1d0e15d0a2a5876923`

```python
        active_distances = [d[index] for index in active]
        count = len(active)
        s1 = math.fsum(active_distances)
        s2 = math.fsum(value * value for value in active_distances)
        denominator = count + penalty * (count * s2 - s1 * s1)
        if not math.isfinite(denominator) or denominator <= 0.0:
            raise RuntimeError("LNWA active-set system is not positive definite")
        candidate = [
            (1.0 + penalty * s2 - penalty * s1 * value) / denominator for value in active_distances
        ]
        keep = [index for index, weight in zip(active, candidate) if weight > tolerance]
```

**Comparison.** Substitute $\bar d=S_1/q$ and $D=S_2-S_1^2/q$ into the code's candidate. It becomes
$$
w_d=\frac1q+\frac{\lambda\bar d}{1+\lambda D}(\bar d-d).
$$
On consecutive ages starting at zero, $D=q(q^2-1)/12$, exactly Eq. (9). [The loop](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/tools/build_weighted_endpoints.py#L236-L247) removes coefficients at or below $10^{-14}$ and recomputes both sums on the survivors. This corresponds to retaining a prefix in the paper's newest-first order and a suffix in the file order. Simply clipping and normalizing once would skip the change in slope.

[The supplied grid](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/configs/opt125m_offline_averaging.yaml#L27-L35) specifies 16 finite positive penalties from 0.001 through 1.0. [The builder](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/tools/build_weighted_endpoints.py#L469-L519) adds LAWA and WMA separately. LAWA supplies $\lambda=0$. Stable is the separate limiting endpoint. For example, at $\lambda=1$ only ages zero and one survive, with weights $2/3$ and $1/3$. [The recorded statistics](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/tools/build_weighted_endpoints.py#L250-L265) would give $m=1/3$, $R=5/9$. These are statistics of the coefficients. The latent mean and noise realizations in [Eq. (4), p. 4](https://openreview.net/pdf?id=GYZUysAiKG#page=4) are unobserved.

## 4. Merge whole model states and retain the provenance

**Main body.** [Eq. (3), p. 4](https://openreview.net/pdf?id=GYZUysAiKG#page=4) defines one convex combination $\theta_T^w=\sum_d w_d\theta_{T-d}$.

**Released code.** [The offline command](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/README.md#L38-L43) calls [the builder](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/tools/build_weighted_endpoints.py#L522-L545). It validates the source configuration and prepares an evaluator. [The merge](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/tools/build_weighted_endpoints.py#L272-L302) initializes one FP32 accumulator per distinct floating-point tensor in the first state.

[tools/build_weighted_endpoints.py, L305–L309](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/tools/build_weighted_endpoints.py#L305-L309) · commit `159bcbc809b2c2566983dc1d0e15d0a2a5876923`

```python
            assert_compatible(reference, state, f"checkpoint step {step}")
            for name, value in state.items():
                if aliases[name] != name or not value.is_floating_point():
                    continue
                result[name].add_(value.to(dtype=torch.float32), alpha=float(weight))
```

**Comparison.** [The final pass](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/tools/build_weighted_endpoints.py#L311-L324) takes nonfloating buffers from the newest checkpoint and reconstructs tied entries by aliasing their canonical tensors. [The output metadata](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/tools/build_weighted_endpoints.py#L584-L620) includes steps, ages, weights, lag and noise factor. Each merged state is saved before evaluation. All 18 averages exist independently of any bit width. A later quantizer loads the whole state once per precision.


## 5. Hold calibration data fixed across endpoints and methods

**Main body.** [§5, p. 8](https://openreview.net/pdf?id=GYZUysAiKG#page=8) applies GPTQ and AWQ at W4, W3 and W2 on the same C4 samples and evaluates held-out RefinedWeb. [Appendix C.1, pp. 43–44](https://openreview.net/pdf?id=GYZUysAiKG#page=43) gives the counts.

**Released code.** After the [averaging manifest](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/tools/build_weighted_endpoints.py#L635-L661) is complete, the [GPTQ launcher](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/GPTQ/launch.py#L12-L26) and [AWQ launcher](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/AWQ/launch.py#L11-L23) dispatch to the same [runner](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/common/runner.py#L23-L57).

[README.md, L50–L52](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/README.md#L50-L52) · commit `159bcbc809b2c2566983dc1d0e15d0a2a5876923`

```bash
python PTQ/GPTQ/launch.py --config PTQ/GPTQ/configs/gptq_opt125m_2b.yaml --prepare-data-only
python PTQ/GPTQ/launch.py --config PTQ/GPTQ/configs/gptq_opt125m_2b.yaml
python PTQ/AWQ/launch.py --config PTQ/AWQ/configs/awq_opt125m_2b.yaml
```

[Source discovery](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/common/source.py#L12-L87) reads the training and averaging manifests. [GPTQ](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/GPTQ/configs/gptq_opt125m_2b.yaml#L7-L32) and [AWQ](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/AWQ/configs/awq_opt125m_2b.yaml#L7-L31) select Stable, both decay endpoints and the averages. [Defaults](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/common/config.py#L56-L67) fill in the AWQ text field and one-sequence microbatch. [Cache selection](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/common/data.py#L35-L73) uses a seeded shuffled English C4 stream for 128 blocks of 512 tokens, then a fixed RefinedWeb shard in physical order for 1,024 validation-length blocks. [Tokenization](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/common/data.py#L188-L215) concatenates nonempty documents with an EOS token before slicing.

[PTQ/common/runner.py, L130–L140](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/common/runner.py#L130-L140) · commit `159bcbc809b2c2566983dc1d0e15d0a2a5876923`

```python
            for bits in config["quantization"]["bits"]:
                if trials[bits] is not None:
                    results.append(trials[bits])
                    continue
                # Each width starts from exactly the floating endpoint, never from a prior trial.
                model.load_state_dict(state, strict=True)
                print(f"[{method.upper()}] W{bits}", flush=True)
                quantization = _quantize(
                    model, calibration, moments, config, method, bits, device, precision
                )
                metrics = _evaluate(model, corpora, config, device, precision)
```

**Comparison.** [The runner](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/common/runner.py#L89-L114) builds a model and measures its unquantized baseline per endpoint. Each unfinished precision reloads the same state. W2 therefore starts from the average itself even when W3 was evaluated immediately before it.

## 6. Follow the actual GPTQ compensation loop

**Main body.** [§3, Eq. (5), Definition 3.2 and Eq. (6), p. 4](https://openreview.net/pdf?id=GYZUysAiKG#page=4) use $G=XX^\top/n$ and a two-group correction problem to analyze GPTQ. [Appendix C.1, p. 44](https://openreview.net/pdf?id=GYZUysAiKG#page=44) specifies the experimental algorithm's damping and block sizes.

**Released code.** [The GPTQ settings](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/GPTQ/configs/gptq_opt125m_2b.yaml#L34-L43) disable activation ordering and set both group and block sizes to 128. For each Transformer block, [the driver](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/GPTQ/gptq_ptq/quantizer.py#L127-L203) registers hooks on [its linear projections](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/GPTQ/gptq_ptq/quantizer.py#L666-L678) and replays the entire current model before replacing any matrix in that block. [FP32 accumulation](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/GPTQ/gptq_ptq/quantizer.py#L54-L84) gives $H=2G$ using token counts. Earlier blocks have already changed. Sibling projections share the same pre-replacement pass.

[Dead inputs](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/GPTQ/gptq_ptq/quantizer.py#L293-L330) have diagonal at most machine epsilon. Their weights become zero and diagonal becomes one. Damping starts at the larger of machine epsilon and 1% of the mean diagonal. [Factorization](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/GPTQ/gptq_ptq/quantizer.py#L488-L513) can increase damping tenfold on each of six attempts to obtain $U^\top U=(H+\delta I)^{-1}$. [Each new group](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/GPTQ/gptq_ptq/quantizer.py#L374-L409) fits a row step $2\max|w|/(2^b-1)$, falling back to one for a zero range. [The symmetric option](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/GPTQ/gptq_ptq/quantizer.py#L550-L600) uses integer zero point $2^{b-1}$. At W2 the decoded multiples of the step are $-2,-1,0,1$.

[PTQ/GPTQ/gptq_ptq/quantizer.py, L411–L419](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/GPTQ/gptq_ptq/quantizer.py#L411-L419) · commit `159bcbc809b2c2566983dc1d0e15d0a2a5876923`

```python
            residual = (current - dequantized) / diagonal_factor

            block_weights[
                :,
                local_column:,
            ] -= residual.unsqueeze(1) * inverse_block[
                local_column,
                local_column:,
            ].unsqueeze(0)
```

**Comparison.** The code subtracts $(w_j-\hat w_j)U_{j,j:}/U_{jj}$ from the remaining current block. This residual has the opposite sign to Eq. (6)'s $\hat w_j-w_j$, hence the subtraction. [The tail update](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/GPTQ/gptq_ptq/quantizer.py#L421-L443) batches those corrections into one multiplication. The two-group definition supplies an analytical model for repeated column decisions. It does not fix the number of groups at runtime.

## 7. Trace the AWQ comparison with the supplied grid

**Main body.** [§5, p. 8](https://openreview.net/pdf?id=GYZUysAiKG#page=8) also evaluates AWQ. [Appendix C.1, p. 44](https://openreview.net/pdf?id=GYZUysAiKG#page=44) specifies asymmetric groups of 128, exponent 0.5 and clipping ratio 0.8.

**Released code.** [The runner](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/common/runner.py#L115-L129) collects moments once per unquantized endpoint for reuse across precisions. [Hooks on decoder linear layers](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/AWQ/awq_ptq/quantize.py#L32-L120) accumulate input squares for all tokens and retain the first 32 input rows for reconstruction.

[PTQ/AWQ/awq_ptq/quantize.py, L257–L263](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/AWQ/awq_ptq/quantize.py#L257-L263) · commit `159bcbc809b2c2566983dc1d0e15d0a2a5876923`

```python
    epsilon = torch.finfo(torch.float32).eps
    activation = second_moment.clamp_min(0).sqrt().clamp_min(epsilon)
    weight_scale = weight.abs().mean(dim=0).clamp_min(epsilon)
    scales = activation.pow(float(alpha)) / weight_scale.pow(1.0 - float(alpha))
    scales = scales.clamp(min=1.0e-4, max=1.0e4)
    scales = scales / torch.sqrt(scales.max() * scales.min()).clamp_min(epsilon)
    return scales
```

[The scoring loop](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/AWQ/awq_ptq/quantize.py#L222-L251) compares outputs on at most 64 evenly spaced weight rows. [The configuration](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/AWQ/configs/awq_opt125m_2b.yaml#L33-L47) supplies exactly one pair of exponent and clipping ratio. Its MSE is diagnostic. The loop has no alternative candidate to select.

[PTQ/AWQ/awq_ptq/quantize.py, L283–L289](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/AWQ/awq_ptq/quantize.py#L283-L289) · commit `159bcbc809b2c2566983dc1d0e15d0a2a5876923`

```python
        minimum = group.amin(dim=1, keepdim=True)
        maximum = group.amax(dim=1, keepdim=True)
        midpoint = (minimum + maximum) * 0.5
        half_range = (maximum - minimum) * (0.5 * float(clip_ratio))
        lower = midpoint - half_range
        upper = midpoint + half_range
        dynamic = (upper - lower).abs() > epsilon
```

**Comparison.** Each column multiplier is proportional to the square root of the ratio of input RMS to mean absolute column weight, subject to the numerical bounds above. Clipping contracts the scaled group's range about its midpoint. [The affine decoder](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/AWQ/awq_ptq/quantize.py#L295-L307) then extends the range to include zero, rounds and clamps codes, and preserves the midpoint for effectively constant groups. [The final pass](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/AWQ/awq_ptq/quantize.py#L153-L169) divides decoded weights by those same multipliers and writes dense weights. Activation scaling does not remain as a separate runtime operation.

## 8. Identify what the reported differences measure

**Main body.** [§4.2, Eqs. (11)–(13), p. 6](https://openreview.net/pdf?id=GYZUysAiKG#page=6) compares expected reconstruction error against a latent mean. [Theorems 4.2 and 4.3, pp. 7–8](https://openreview.net/pdf?id=GYZUysAiKG#page=7) give conditional tolerance and precision thresholds. [§5, pp. 8–9](https://openreview.net/pdf?id=GYZUysAiKG#page=8) evaluates a different observable, the change in next-token loss relative to LAWA at fixed precision.

**Released code.** [Evaluation](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/common/runner.py#L215-L250) computes summed shifted cross entropy divided by the actual target count on both FineWeb-Edu validation and RefinedWeb. The exponent for perplexity is capped at 700.

[PTQ/common/runner.py, L147–L154](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/common/runner.py#L147-L154) · commit `159bcbc809b2c2566983dc1d0e15d0a2a5876923`

```python
                    "delta_from_baseline": {
                        split: {
                            key: values[key] - baseline["metrics"][split][key]
                            for key in ("loss", "perplexity")
                        }
                        for split, values in metrics.items()
                    },
                }
```

**Comparison.** This saved difference compares a quantized endpoint to **its own unquantized state**. To obtain the paper's $\Delta\mathrm{NLL}(\lambda)$ from [the exported table](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/common/runner.py#L304-L344), select RefinedWeb, fix method and precision, then subtract the LAWA loss from each LNWA loss. The pipeline does not estimate the conditional latent trajectory, solve for $b_{\rm crit}$ or select a penalty from Eq. (23). The [optional checkpoint](https://github.com/MOFA-LAB/weight-averaging-for-ptq/blob/159bcbc809b2c2566983dc1d0e15d0a2a5876923/PTQ/common/runner.py#L155-L177) contains fake-dequantized tensors and is disabled in both configurations. Dense evaluation here establishes no packed inference path.

**Verification boundary.** This static reading follows the OPT-125M recipe through both quantizers. The step numbers and kernel example are arithmetic consequences of the settings. No training, cache creation, benchmark run, alternate-size execution or independent test of the theorem assumptions was performed.
