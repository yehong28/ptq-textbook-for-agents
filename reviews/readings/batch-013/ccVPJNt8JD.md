# Hadamizer — Spatio-Temporally Adaptive Hadamard Rotation for Low-Precision Distributed Optimization

Coverage | Paper: pp. 1–18 of 18 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision only, no archived author replies or follow-ups

[Manuscript](https://openreview.net/pdf?id=ccVPJNt8JD#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=ccVPJNt8JD) · [Chair](https://openreview.net/forum?id=ccVPJNt8JD&noteId=zO6HPIKyGy) · [Reject](https://openreview.net/forum?id=ccVPJNt8JD&noteId=iF0rI2gbus)

## Does a rotation change the optimizer?

A distributed trainer pays to move gradients and to keep Adam’s history resident. Hadamizer fits a signed Hadamard transform within a device’s shard, regenerating shared random signs from a key. Grad changes signs every step, stochastically rounds blocks to INT8 for communication and returns to the original basis. State keeps one key while accumulating compressed moments. These are separate training experiments, explicitly so on p. 7. The 62.5% state saving and 50% gradient saving in Table 3 (p. 6) apply to different resources and configurations.

The distinction goes deeper than memory lifetime. A fresh transform gives a concentration argument conditional on the current gradient. Unbiased rounding can still generate uncorrelated errors across steps with a fixed key. Neither observation proves better training along a trajectory altered by those errors (pp. 13–15). The first moment can be moved between bases linearly. The coordinatewise second moment has discarded cross-products needed to do that. Even without rounding, Adam in a rotated basis induces a different preconditioner in the original coordinates (Appendix A.3, p. 16).

## How to audit a speed claim

[n7P7](https://openreview.net/forum?id=ccVPJNt8JD&noteId=CTwXq6cICA) traces the abstract’s accuracy and speed to different variants and catches a second switch. The stated Gemma3-270M threshold of one million parameters gives Grad 3.8120 cross-entropy at 159.97 ms and State 3.4262 at 168.79 ms. The main comparison uses two million, giving 3.7118 at 150.92 ms and 3.4197 at 154.69 ms respectively (Table 5, p. 8). The latter State result is competitive with the roughly 155 ms Adam baseline. Grad pays for its faster step in loss. Table 8 (p. 17) uses the first threshold. Other unresolved issues include aggregation with device-specific scales, block choices inconsistent with the stated rule, and the missing plain blockwise INT8 controls. Table 10 even identifies meshes where a tile exceeds the local shard.

[k11q](https://openreview.net/forum?id=ccVPJNt8JD&noteId=KyuRdwvLM6) finds the engineering useful but the conceptual framing inflated. Their 11.20% loss penalty versus HALO also uses the first threshold. Pairing the advertised 9.58% throughput gain with the second threshold and the same HALO loss of 3.4284 gives about 8.27% worse cross-entropy. The reviewer’s time-to-equal-quality question stands. They also ask for the unquantized rotated optimizer and actual INT4 training beyond the reconstruction measurements in Table 11. They like the key ablation in Table 6. As n7P7 observes, naïvely reinterpreting history under fresh signs is a particularly weak control.

[tGRh](https://openreview.net/forum?id=ccVPJNt8JD&noteId=U9stcO7K57) wants separate learning-rate tuning for Muon, a communication-efficient comparator such as Dion3 and all eight key choices for gradients and both moments. Re-encoding a noisy gradient in the state basis can introduce a second perturbation. Separate wins provide little evidence about that interaction. No rebuttal appears. The [chair](https://openreview.net/forum?id=ccVPJNt8JD&noteId=zO6HPIKyGy) cites unresolved questions in recommending [rejection](https://openreview.net/forum?id=ccVPJNt8JD&noteId=iF0rI2gbus).

## What survives

The local kernel timings in Tables 4 and 10 support avoiding unnecessary collectives where the transform fits. For training, cross precision with optimizer basis first, then add communication compression to each cell. At one documented coverage threshold, report bytes including scales and elapsed time to the same held-out loss. That would distinguish a cheaper representation from the discovery of a better optimizer.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [n7P7](https://openreview.net/forum?id=ccVPJNt8JD&noteId=CTwXq6cICA) | 70 | substantive | Traces speed and quality to different variants and checks the parameter threshold used for the small model. |
| [tGRh](https://openreview.net/forum?id=ccVPJNt8JD&noteId=U9stcO7K57) | 70 | substantive | Specifies separate optimizer tuning and a full factorial comparison of precision choices. Both target concrete confounds. |
| [k11q](https://openreview.net/forum?id=ccVPJNt8JD&noteId=KyuRdwvLM6) | 60 | mixed | Distinguishes engineering value from framing. The numerical penalty is sensitive to which threshold is compared. |

<!-- checked pages=1-18 reviews=all discussion=all -->
