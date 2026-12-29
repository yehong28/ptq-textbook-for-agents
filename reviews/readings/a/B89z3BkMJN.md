# Data-Adaptive Transforms Can Improve the Accuracy of Quantization-Aware Training

Coverage | Paper: pp. 1–40 of 40 in the archived text extraction, including references and appendices. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 8 author replies and 1 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=B89z3BkMJN#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=B89z3BkMJN) · [Chair](https://openreview.net/forum?id=B89z3BkMJN&noteId=ataCJ9NmX2) · [Accept](https://openreview.net/forum?id=B89z3BkMJN&noteId=IuOeS3otK2)

## What happens when a correction moves during learning?

TWIST adapts WUSH, a way of transforming activations and weights together that preserves their unquantized product. Pretraining uses moments from earlier batches to avoid future tokens influencing earlier ones, refreshes the forward transform every 20 steps, then freezes it at 75% of training. Distillation and fine-tuning begin with a single calibration. In the backward pass the randomized part changes every step (§§3.2 and 4.3, pp. 4 and 8). The schedule depends on which computation is being quantized.

The reason to freeze is unusually testable. Table 5 (p. 22) evaluates an old and new transform at the same master weights. At 90% of 200M W4A4 training, a refresh reduces median local error by 0.1% on cached inputs while increasing loss by 2 ± 1 millinats when applied across the network. Figure 8 (p. 21) shows a separate W3A3 run losing its lead late without freezing. Theorem E.8 concerns a fixed transform under a noise model in linear regression. The nonlinear extension covers weight-only quantization and explicitly leaves the ranking of different trajectories open (pp. 29, 34–40).

## Which competing explanations survived?

- [iasg](https://openreview.net/forum?id=B89z3BkMJN&noteId=nJCSLytEYP) questioned novelty over WUSH and RoSTE and asked what distinguished a shifting basis from ordinary disagreement between local and global objectives. The [response](https://openreview.net/forum?id=B89z3BkMJN&noteId=cMRf0nuoqu) separates error norm from direction. After refresh, errors were nearly orthogonal to their predecessors. The reported cost of replacing all transforms went from 0.3 millinats at 8% to 13 at 71%. Full-precision models also grew more sensitive to perturbations. This supports growing sensitivity to a new error pattern while leaving room for a general convergence effect. A [periodic RoSTE comparison](https://openreview.net/forum?id=B89z3BkMJN&noteId=CZha1Hf4Yc) barely changed 200M W3A3 validation loss from Hadamard. The [reviewer deferred judgment](https://openreview.net/forum?id=B89z3BkMJN&noteId=6ZsZT4B8m7).
- [9ybh](https://openreview.net/forum?id=B89z3BkMJN&noteId=gl72j6esnu) spotted that the INT3 comparison in Table 1 (pp. 6–7) changed both transform and scale granularity. The [crossed experiment](https://openreview.net/forum?id=B89z3BkMJN&noteId=AIOxfz6X2y) retains an advantage with identical per-row scaling at 200M, 430M and 800M. At 800M the losses are 2.567 versus 2.585. Group-64 scaling improves TWIST further to 2.558 but makes Hadamard less stable. The original 3B headline concerns a fraction of the gap to full precision, with no comparable 3B crossed result here.
- [oWeT](https://openreview.net/forum?id=B89z3BkMJN&noteId=vOI2ltRuUZ) and 9ybh asked about time and noisy downstream estimates. The [authors shortened runs using measured refresh costs](https://openreview.net/forum?id=B89z3BkMJN&noteId=mGzOZAPV3D). Refreshing every 100 steps beats Hadamard in all six time-adjusted comparisons, whereas the original interval of 20 slightly loses at 430M INT4. The same reply reports three fresh training runs and five decoding samples per checkpoint on 4B INT3 joint quantization. TWIST averaged 55.4 on MATH-500 against Hadamard’s 53.2 and adapted RoSTE’s 52.8. [Problem-level resampling](https://openreview.net/forum?id=B89z3BkMJN&noteId=hrUUHhUjGH) also supported those differences. The archived parent note for that reply is missing. [Repeated distillation](https://openreview.net/forum?id=B89z3BkMJN&noteId=Vw6SHw2EHl) strengthened teacher-fidelity evidence while leaving small INT4 downstream differences unresolved.

## Verdict

The [chair](https://openreview.net/forum?id=B89z3BkMJN&noteId=ataCJ9NmX2) credited the error-direction explanation and backward stability in accepting the paper. Native low-precision training speed remains open. Appendix B (p. 18) times inference kernels, and Appendix C (p. 19) describes BF16 simulation. For other adaptive methods, compare a refresh at several checkpoints while preserving weights, data and perturbation size. A drop in local error can coincide with a growing cost of changing *which* mistakes the model makes.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [oWeT](https://openreview.net/forum?id=B89z3BkMJN&noteId=vOI2ltRuUZ) | 60 | substantive | Relates repeated refresh costs to noisy downstream estimates. The follow-up evidence is mainly from the authors. |
| [iasg](https://openreview.net/forum?id=B89z3BkMJN&noteId=nJCSLytEYP) | 70 | substantive | Asks what distinguishes a moving basis from ordinary local versus global disagreement and names specific prior alternatives. |
| [9ybh](https://openreview.net/forum?id=B89z3BkMJN&noteId=gl72j6esnu) | 70 | substantive | Detects simultaneous changes in scale granularity and transform in the INT3 comparison. A crossed test follows. |

<!-- checked pages=1-40 reviews=all discussion=all -->
