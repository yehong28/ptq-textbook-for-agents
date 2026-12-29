# Towards a Unified Theory of Quantization and Sparsity

Coverage | Paper: pp. 1–22 of 22 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 3 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=H5mWJwM20M#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=H5mWJwM20M) · [Chair](https://openreview.net/forum?id=H5mWJwM20M&noteId=hZUdbcvmKn) · [Reject](https://openreview.net/forum?id=H5mWJwM20M&noteId=Ne2JSgIZo5)

## When changing order also changes the information available

Nearest rounding on a common symmetric max-scaled grid preserves magnitude order up to ties if ties are resolved consistently. Magnitude pruning leaves the scale unchanged whenever a maximum survives. Thus quantizing first can erase the distinctions needed at the pruning threshold. Theorem 1 (pp. 3–4) gives a weak inequality across tensor norms. With an isotropic positive Hessian at a stationary point this transfers locally to quadratic loss. Theorem 3 changes to diagonal curvature, curvature-weighted pruning and sufficiently fine steps. Theorem 4’s unsigned cross term permits further investigation (pp. 5–7).

The proposed quantization-aware sparsifier takes the mask from the **original** weights and applies it after AWQ. At 25% target sparsity, OPT-125M INT8 perplexity changes from 8048.963 with naive quantize-first to 35.651 with the original mask, near 35.619 for prune-first (Tables 1–2, p. 8). At 10% INT4 the original-mask variant narrowly beats prune-first, 29.864 versus 29.913. Retaining rankings or doing short retraining (p. 9) is proposed only. A user who receives just the quantized checkpoint lacks that original ranking.

## What survives the exchange?

[cNqy](https://openreview.net/forum?id=H5mWJwM20M&noteId=8hMGxeSfhX) asks where a strict reversal follows and why only AWQ, one model and few settings were tried. [The authors](https://openreview.net/forum?id=H5mWJwM20M&noteId=Nd8sJrCA1O) acknowledge that the unknown sign alone establishes no example and correct the pruned-coordinate error. The empirical example changes the pruning algorithm too.

[Sg9T](https://openreview.net/forum?id=H5mWJwM20M&noteId=Nh0ssYVSlj) sees little advance over the prior L1 result and questions curvature, unchanged quantization perturbations and relevance to modern algorithms. [The authors](https://openreview.net/forum?id=H5mWJwM20M&noteId=8kSgSiIZ45) defend a proof of a restricted case and [the reviewer closes discussion](https://openreview.net/forum?id=H5mWJwM20M&noteId=Bn9i7vte9e). Check the objection itself. With zero preserved, equality of quantization **errors** before and after pruning requires any removed weight to have had zero rounding error, meaning exact representability. A nonzero weight rounded to zero fails that test. Appendix F (pp. 21–22) clarifies the intended order where p. 5’s subscripts appear swapped.

[9bPN](https://openreview.net/forum?id=H5mWJwM20M&noteId=OKMR0oLSh6) checks the proof against the statement, group scaling against the reported scripts and the unexpected INT8 loss against INT4. [The authors](https://openreview.net/forum?id=H5mWJwM20M&noteId=EuSw6yIaiK) correct notation and suggest precision-specific channel scales. [9bPN accepts its plausibility](https://openreview.net/forum?id=H5mWJwM20M&noteId=XpnHZMXW3B). The practical step bound, naive and curvature-weighted controls, and separate quantization and pruning runs remain open. The [chair](https://openreview.net/forum?id=H5mWJwM20M&noteId=hZUdbcvmKn) rejects on novelty, assumptions and validation.

## A decisive control hidden in the definition

Appendix B (p. 15) removes **every** score at or below the cutoff. A single occupied bin crossing it can overshoot the target. Appendix C (p. 17) reasons about swapped pairs, overlooking an extra deletion with no corresponding addition. Measure achieved nonzeros and loss for thresholding, exact-count random tie resolution and original-order tie resolution, holding scales fixed. This separates excess removal from lost ranking. Then refit scales alone. Similar perplexities cannot establish equality of perturbation vectors.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [cNqy](https://openreview.net/forum?id=H5mWJwM20M&noteId=8hMGxeSfhX) | 60 | substantive | Spots the pruned-weight error and separates an unsigned expression from a strict reversal. Overstates support for arbitrary algorithm pairings. |
| [Sg9T](https://openreview.net/forum?id=H5mWJwM20M&noteId=Nh0ssYVSlj) | 60 | mixed | Identifies how access to original magnitudes changes the problem. Confuses zero quantization error with quantization to zero. |
| [9bPN](https://openreview.net/forum?id=H5mWJwM20M&noteId=OKMR0oLSh6) | 80 | substantive | Cross-checks definitions, appendix, scripts and an unexpected precision reversal, then revisits the resolution. The proposed scaling explanation remains untested. |

<!-- checked pages=1-22 reviews=all discussion=all -->
