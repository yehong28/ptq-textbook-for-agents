# Three experiments prompted by the PTQ reviews

**Start with the packed-byte comparison.** An arithmetic discrepancy already affects which baseline is appropriate. The second experiment asks whether eigendecomposition earns its cost. The third tests whether flatness predicts errors beyond direct measurements. Each proposal has a CPU check and a separate model experiment. Only the CPU checks below have run. The pilot sizes and decision thresholds are proposals.

[Review ledger](reconciled.csv) · [Offline checks](checks.py) · [Paper timing guide](../compute_guide.md)

## 1. Does a quality gain survive equal stored bytes?

**Evidence.** [PTQTP v1, §3 and Appendix A.3, Eq. 13](https://arxiv.org/html/2509.16989v1) uses two ternary planes. A single ternary symbol has log₂(3) ≈ 1.585 bits of state capacity. Two unrestricted symbols have nine joint states, or log₂(9) ≈ 3.170 bits. Neither quantity measures the serialized layout. The paper assigns two physical bits per symbol and two FP16 scales per group. For width divisible by group size k, the stated rate is

```
R = (2 × 2 × n × d + 2 × 16 × n × d/k) / (n × d)
  = 4 + 32/k bits per weight.
```

The saved objection, item 4 (workspace file `ptq/rejected_papers/00-quick-review-summaries.md`) correctly questions the 1.58-bit label. Its alternative estimate also needs a defined encoding. With n = 1,024 and d = 4,096, the FP16 layer takes 8 MiB. At one group per row, the two planes alone require 2 MiB and the scales require 4 KiB. The appendix’s 1.004 MB example and 7.96× ratio conflict with its equation.

| Group size | Bits/weight | Payload and scales | FP16 compression |
|---:|---:|---:|---:|
| 4,096 | 4.0078125 | 2.00390625 MiB | 3.9922× |
| 128 | 4.25 | 2.125 MiB | 3.7647× |

**Completed check.** [The fixture](checks.py) round-trips all nine trit pairs in a reference encoding using two four-bit pairs per byte, appends binary16 scales, and verifies the byte counts. This validates the calculation under the stated layout. Released checkpoint and runtime allocations remain unmeasured. Padding, permutation tables, layer exclusions and index buffers can change actual usage.

**Pilot.** Start with three gate-projection layers at early, middle and late depth from one Llama-2-7B checkpoint, if available. Compare the published two-plane recipe at g128 against symmetric W4 GPTQ at g64 with one FP16 scale and no zero point. Both have 4.25 planned bits per weight. Include a W4 g128 control at 4.125. Use a single device and process one layer at a time. Fix FP16 activations, 128 calibration sequences of length 2,048, the same three calibration draws and a disjoint held-out split. This gives 27 layer fits. Freeze any ordering or charge the stored permutation. Count physical bytes after export and after reloading. Verify decoded tensors and output agreement before timing.

**Decision.** Compare held-out relative output error only when total packed bytes agree within 1%. Otherwise report a quality-versus-bytes curve. Advance to full-model perplexity and task accuracy if the two-plane scheme reduces median relative output error by at least 5% at two of three depths across the three draws. Stop the performance claim if an apparent advantage disappears at equal storage. Archive all layers even on a failed screen.

**Separate speed question.** [PTQTP Appendix A.4, Table 5](https://arxiv.org/html/2509.16989v1) already reports gate-projection timing. Llama-2-7B at sequence length one takes 0.120 ms on RTX 4090 versus 0.085 for GPTQ-4 and 0.122 for FP16. GPTQ-4 is faster in all nine rows. Repeat with native kernels after warmup, synchronized timing, median and p95, and three lengths. Record dense fallback separately. A layer result cannot establish end-to-end token throughput.

The same inventory would clarify why [BAQ’s OPT-2.7B histogram](../evidence/BAQ-p008.md) yields about 2.01 bits while Table 1 gives 1.92. Record counts by tensor, number of represented weights per allocation and excluded parameters before adding metadata. Adding overhead to the histogram cannot lower its mean.

## 2. Does a projected weight target improve held-out output beyond fitting the scale directly?

**Evidence.** [Null-space optimization v1, §3.3, Eqs. 7–9](https://arxiv.org/html/2506.11044v1) computes a target row h = w − (w − q)Δ for full-precision row w, quantized row q and projector Δ. The method folds a fitted scalar into the quantized scale. For a nonzero row q, exact representation requires h to lie on the line spanned by q. Regularization can bias even a reachable target.

```
α = (q·h + λ)/(q·q + λ)             projected-target fit
β = ((qX)·(wX) + λ)/(‖qX‖² + λ)     direct calibration-output fit
```

Here X contains activation columns and both fits penalize squared departure from one. β follows by differentiating the penalized output loss. Its calibration advantage on its own objective is automatic. Held-out performance is the meaningful test. [OSAQ v1, Fig. 1 and Table 9](https://arxiv.org/html/2605.04738v1) supplies a related motivation for checking low-energy subspace stability across inputs. It reports SpinQuant W4A4 WikiText-2 perplexity changing from 5.90 to 5.84 on Llama-2-7B with OSAQ.

**Completed check.** Set w = (1.25, 0.75, 1.25), q = (1, 1, 1), X = [e₁, e₂] and Δ = diag(0, 0, 1). The ideal h = (1.25, 0.75, 1) preserves the two observed coordinates exactly. The [regularized fit](checks.py) with λ = 0.2 gives α = 1 and squared output error 0.125. This establishes a representational limit even with an exact null direction. It leaves the empirical value of a useful approximation open.

**Pilot.** Cache full-precision inputs for attention output and MLP down projections at three depths of one 1–3B checkpoint. Use three disjoint 64 × 512 calibration draws from prose. Evaluate on separate prose and code. Freeze GPTQ codes, group boundaries, activation precision and scale storage. Compare no correction, α using the paper’s 0.1 spectral ratio, β and a rank-matched random subspace. Fit one multiplier per output row for each arm. Use the same predeclared regularization grid including zero, choosing on separate validation sequences. This yields 72 layer–draw–arm comparisons with shared quantization.

**Decision.** For each layer and draw, log eigensolver wall time, peak memory, residual ‖h − αq‖, held-out relative output error and the fraction of held-out activation energy in the proposed null space. Compare to the random subspace at equal rank. Advance only if α improves median error over β by at least 2% on both held-out domains and beats the random control. A gain limited to calibration data or one domain weakens the transfer claim. A tie favors the cheaper measured fit.

## 3. Can channel flatness select a transform before a block is evaluated?

**Evidence.** [FlatQuant v4, Fig. 1](https://arxiv.org/pdf/2410.09426v4#page=3) represents each channel by its Frobenius norm. [Fig. 7 and the accompanying text](https://arxiv.org/pdf/2410.09426v4#page=9) compare the vector d of channel norms to a uniform vector with the same Euclidean norm. The plotted losses fall during training. The [published kernel study, §4.3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=7) addresses a different question, reporting up to 2.30× prefill and 1.76× decode speedups on RTX 3090 at batch 64.

**Completed check.** Start with either magnitude list below. Append its negatives in order to obtain a centered row. Stack all ten cyclic shifts of this row to form a matrix. Every channel has the same multiset within each matrix. For both matrices each channel norm is √5392, the distance to the uniform vector is zero, and the row variance, kurtosis and maximum magnitude agree.

| Positive magnitudes | Symmetric INT4 step | Weight MSE |
|---|---:|---:|
| 1, 2, 11, 13, 49 | 7 | 3.0 |
| 1, 7, 7, 14, 49 | 7 | 0.2 |

The [calculation](checks.py) rounds to the nearest multiple of 7 on the range −49 to 49. Equal flatness permits **15× different MSE**. Grid positions matter. A second calculation applies the downstream map diag(10, 1) to errors (0.1, 0) and (0, 0.2). Local squared errors 0.01 and 0.04 become 1 and 0.04. Even local MSE can reverse the downstream ranking. Both examples test sufficiency. Neither measures a trained transformation.

**Pilot.** Sample six blocks from each of two small model families. In each block generate eight equivalent transform candidates, including the identity and fixed orthogonal rotations paired with their inverses. Check floating-point equivalence before W4A4 quantization. Pin clipping, rounding, group size and activation calibration. Compute flatness, unweighted grid MSE and calibration-input-weighted error on one split. For each of 96 block–candidate pairs, measure block-output error on disjoint prose and task-like examples, keeping upstream states fixed. Record the full candidate grid. Compare each selection rule’s held-out error with the best observed candidate for that block.

**Decision.** Use one family to set any combination weights and lock them before evaluating the other. If adding flatness to the grid-error predictor fails to reduce median held-out selection regret on both domains, stop treating it as an extra selector for this setup. If it helps, repeat across seeds and measure end-to-end accuracy before generalizing. The [FragCal recheck](../../research_opportunities/fragcal/README.md) shows why this last step matters. In 16 of 29 reported cells, task accuracy and fixed-reference reconstruction error both increase.

## Reporting the pilots

Use stable checkpoint and tokenizer revisions, store the split IDs and random seeds, and publish per-block rows including failures. Report model-level results separately from variation across draws and layers. The proposed thresholds are screening decisions for a small pilot. They carry no statistical confidence guarantee. A full replication requires broader models, paired uncertainty estimates and deployment measurements.
