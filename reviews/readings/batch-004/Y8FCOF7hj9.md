# Curvature Is a Budget — Coordinates Before Resolution in Second-Order Quantization

Coverage | Paper: pp. 1–20, all extracted text including references and appendices. The substantive rebuttal described by the chair is absent from the archive | Reviews: 3/3 | Discussion: 1/1 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · Y8FCOF7hj9](https://openreview.net/pdf?id=Y8FCOF7hj9) · [Reject](https://openreview.net/forum?id=Y8FCOF7hj9&noteId=jSbDqQ8PBe)

## How to distinguish a broken calibration handoff from a weak quantizer

[Equations 1–5, p. 3](https://openreview.net/pdf?id=Y8FCOF7hj9#page=3) start with a function-preserving change from weights W and inputs x to WT and T⁻¹x. The physical input second moment becomes T⁻¹HT⁻ᵀ. GPTQ may instead have factored a matrix M from old inputs. If UᵀU = M⁻¹, the completed sweep’s weight residual is ZU, where Z collects its normalized per-column innovations. GPTQ measures the squared norm of Z. The layer incurs an error weighted by U(T⁻¹HT⁻ᵀ)Uᵀ. This identity lets us evaluate an actual trajectory. Changing M also changes Z. The [spectral intervals in Table 10](https://openreview.net/pdf?id=Y8FCOF7hj9#page=15) straddle one in every measured case, leaving the direction of distortion empirical.

[Proposition 4.1 and Corollary 4.2](https://openreview.net/pdf?id=Y8FCOF7hj9#page=4) ask when a *truncated cache* can be reused exactly within the same format. The transform must preserve both the retained block subspace and its complement. A fully mixing block-128 Hadamard works inside aligned blocks of 128 or 256. For a desired block-32 metric, transport richer statistics first or collect after transformation. This explains how [Table 5](https://openreview.net/pdf?id=Y8FCOF7hj9#page=12) can report an effective aligned block-32 approximation despite the failure of a block-32 cache to commute with that transform. The 9.7 MB versus 1.44 GB example at width 18,944 counts stored FP32 coefficients.

## Three readings of the same evidence

[9MMf](https://openreview.net/forum?id=Y8FCOF7hj9&noteId=1tzSL2wt7O) saw an important interaction with an existing one-line fix, and doubted the no-transform baselines where round-to-nearest beats GPTQ. [Table 1](https://openreview.net/pdf?id=Y8FCOF7hj9#page=5) puts Qwen2.5-7B at 8.216 versus 8.231, inside the paper’s 0.10423 tie band derived from two constructions of aligned curvature [in Table 11](https://openreview.net/pdf?id=Y8FCOF7hj9#page=16). Llama-3.1-8B at 7.000 versus 10.429 is a genuine anomaly. Neither comparison changes the matrix while holding *rotated* weights fixed. Also, the commutation result concerns truncation and coordinate transport, rather than commuting the transform with rounding.

[BpUg](https://openreview.net/forum?id=Y8FCOF7hj9&noteId=lmbuN1QUwd) credited the matched comparison. Stale dense curvature loses to rotated rounding on five of seven four-bit checkpoints under the authors’ tie convention, and aligned block-32 beats stale dense on all seven. The [three-draw failure on Qwen2.5-3B](https://openreview.net/pdf?id=Y8FCOF7hj9#page=14) at stale block-128 is striking. Even so, QuIP and QuIP# already transform their curvature. How prevalent is the incorrect workflow, and what can someone do beyond maintaining consistency? [Appendix P](https://openreview.net/pdf?id=Y8FCOF7hj9#page=19) separates three very different observations. Omitting a setting in LightCompress is executable and costly, though its official example is correct. The suspicious QuaRot export branch failed a lookup *before* the implicated hook, and its fake-quant path is aligned. The NVIDIA candidate path can undo the rotation. None demonstrates a corrupted published evaluation.

[nv3w](https://openreview.net/forum?id=Y8FCOF7hj9&noteId=9PT0vTsuHr) liked the mathematics and experiments and pressed on introductory clarity, positivity, activation quantization, attention and why extreme failures had escaped notice. Positive definiteness of the original second moment is a stronger condition than semidefiniteness. [Corollary 3.2](https://openreview.net/pdf?id=Y8FCOF7hj9#page=4) needs that condition and no damping. The main identity only needs an invertible positive-definite supplied matrix. Actual sweeps usually add ridge. A projection within attention fits the linear analysis. Quantizing activations or analyzing nonlinear attention end to end would require additional terms.

## Verdict and test to retain

The only archived [author message](https://openreview.net/forum?id=Y8FCOF7hj9&noteId=tPxx7zhKyL) refers to earlier exchanges without giving them. The [chair](https://openreview.net/forum?id=Y8FCOF7hj9&noteId=9VtPUczfG8) reports that activation ordering resolved the baseline concern and mentions new post-sweep checks and block memory savings. Those rebuttal details cannot be verified here. The manuscript’s own [activation-order controls](https://openreview.net/pdf?id=Y8FCOF7hj9#page=16) concern different checkpoints. The chair rejected on significance after discounting the soundness objection.

Count severity and incidence separately. For a more convincing detector, sample actual configurations, log where each second moment was captured, and compare independently collected layer errors with the proposed check. Include correct rotations, ordinary changes of calibration sample, damping and deliberate mispairing. [Table 18](https://openreview.net/pdf?id=Y8FCOF7hj9#page=17) already distinguishes data changes from coordinate changes on two checkpoints. Report false alarms and naturally occurring cases before estimating practical impact.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [9MMf](https://openreview.net/forum?id=Y8FCOF7hj9&noteId=1tzSL2wt7O) | 70 | substantive | Identifies a specific existing configuration switch and checks two no-transform cases where rounding beats GPTQ. |
| [BpUg](https://openreview.net/forum?id=Y8FCOF7hj9&noteId=lmbuN1QUwd) | 70 | substantive | Relates curvature transport to prior coordinate changes and asks how often mismatch occurs outside the documented export paths. |
| [nv3w](https://openreview.net/forum?id=Y8FCOF7hj9&noteId=9PT0vTsuHr) | 60 | mixed | Questions positivity and the scope of the failure examples. Some concerns are solely introductory wording. |

<!-- checked pages=1-20 reviews=all discussion=all -->
