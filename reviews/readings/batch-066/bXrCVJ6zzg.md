# ProtoFlow — Prototype-Guided Flow Matching for Multivariate Time Series Forecasting

Coverage | Paper: pp. 1–20, all extracted text including references, through Appendix D. The chair describes a rebuttal absent from this archive | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · bXrCVJ6zzg](https://openreview.net/pdf?id=bXrCVJ6zzg) · [Accept](https://openreview.net/forum?id=bXrCVJ6zzg&noteId=ybbAvcbe6x)

## Does the starting distribution help because it contains prototypes?

ProtoFlow trains a cosine-quantized autoencoder on multivariate future windows. It then freezes that tokenizer, estimates component weights and local directions from training examples, samples a perturbed prototype independently at each latent position and normalizes it. A flow model conditioned on history and time features predicts the whole future sequence in parallel [Eqs. 6–17](https://openreview.net/pdf?id=bXrCVJ6zzg#page=4). [Algorithms 1–3](https://openreview.net/pdf?id=bXrCVJ6zzg#page=18) expose a second change. During autoencoder training the decoder receives discrete codebook embeddings. At inference it receives continuous endpoints of Euler integration.

For a 96-step forecast, [Table 2](https://openreview.net/pdf?id=bXrCVJ6zzg#page=7) gives average aggregate CRPS of 0.153 for autoregressive VQ, 0.123 for Gaussian-initialized flow in that latent space and 0.116 for prototype initialization. These contrasts separate generation strategy from prior choice only approximately. [Table 3](https://openreview.net/pdf?id=bXrCVJ6zzg#page=8) allows the Gaussian, uniform prototype and frequency-weighted prototype variants 50, 50 and 3 integration steps on Solar. This is promising for few-step forecasts but leaves a fixed-budget frequency effect unresolved. [Table 4](https://openreview.net/pdf?id=bXrCVJ6zzg#page=9) shows little change in Solar reconstruction MSE from 256 to 512 codes while the frequency-weighted forecast error jumps from 0.638 to 0.993.

## Three reviewer arguments

- [rekV](https://openreview.net/forum?id=bXrCVJ6zzg&noteId=4xi6wyFzsy) values codebook reuse and joint generation but asks for evidence on the training objective actually used. [Proposition 3.1](https://openreview.net/pdf?id=bXrCVJ6zzg#page=5) and [Appendix A](https://openreview.net/pdf?id=bXrCVJ6zzg#page=13) minimize squared displacement over couplings under an assumed ordering of Wasserstein distances. Training samples endpoints independently. The reviewer also identifies scale and step-budget confounds and asks for longer horizons, shifted frequencies and per-variable accuracy. The [aggregate metrics](https://openreview.net/pdf?id=bXrCVJ6zzg#page=16) can hide cancellation across variables.
- [5xQh](https://openreview.net/forum?id=bXrCVJ6zzg&noteId=7ne8PpqK6J) asks how centers, local basis vectors, scales and perturbation strength are estimated. Algorithm 2 leaves this to a single estimation step. A unit target and unit prototype share a radius, whereas a standard Gaussian has expected squared radius equal to the latent dimension, 128–512 in [Table 6](https://openreview.net/pdf?id=bXrCVJ6zzg#page=16). Test a normalized Gaussian, zero and isotropic perturbations and the learned local model with the same solver budget. Another sharp test reuses each generated endpoint and decodes both directly and after cosine reassignment. Plot angular drift and norm drift separately against step count alongside accuracy and diversity. This would distinguish reaching valid codes from a decoder tolerating off-code inputs. The reviewer also requests variable-count scaling and direct dependency tests.
- [8yJu](https://openreview.net/forum?id=bXrCVJ6zzg&noteId=9tETHPZoNo) finds the simple combination worthwhile but asks what Fig. 4 actually measures, why training needs 4.08–7.49 times TSFlow memory, and whether more function evaluations change the optimal codebook size. The reviewer also flags abbreviated algorithms, figure crowding and citation coverage. The manuscript describes distance between generated forecasts and observations, which leaves the initial source-to-target ordering in Eq. 21 unverified.

The [chair](https://openreview.net/forum?id=bXrCVJ6zzg&noteId=amv3YVpZXz) reports new theory, controls, implementation details and two increases to weak accept, retaining theoretical reservations. No rebuttal or rating-change comments appear here. Those additions cannot be assigned to specific tests or reviewers from this archive.

## What survives omitting the explicit denial

[5xQh](https://openreview.net/forum?id=bXrCVJ6zzg&noteId=7ne8PpqK6J) explicitly denies AI assistance for evaluation or drafting through polishing. That is a self-report. [Authors disclose assistance](https://openreview.net/pdf?id=bXrCVJ6zzg#page=10) with literature, writing, experimental feedback, formatting and code. Even omitting 5xQh, both remaining reports question the theoretical bridge, and rekV independently raises scale, aggregation and unequal budgets. With independent endpoints the expected squared displacement equals their two second moments summed minus twice the dot product of their means. Measure that quantity after matching scale and compare velocity prediction error at fixed flow times. The endpoint re-quantization proposal is specific to 5xQh in this discussion.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer rekV](https://openreview.net/forum?id=bXrCVJ6zzg&noteId=4xi6wyFzsy) | 60 | substantive | Contrasts optimal coupling with the actual independent draw and identifies the unequal integration budgets. Does not derive the independent objective or test it. |
| [Reviewer 5xQh](https://openreview.net/forum?id=bXrCVJ6zzg&noteId=7ne8PpqK6J) | 80 | substantive | Explicitly denies AI use. Independently identifies the scale factor and the discrete-to-continuous decoder mismatch and proposes a paired endpoint experiment. No implementation check is available. |
| [Reviewer 8yJu](https://openreview.net/forum?id=bXrCVJ6zzg&noteId=9tETHPZoNo) | 60 | mixed | Separates an unverified premise from what the plotted distance could show and asks for a solver-budget interaction. The memory concern lacks a specific component test. |

<!-- checked pages=1-20 reviews=all discussion=all -->
