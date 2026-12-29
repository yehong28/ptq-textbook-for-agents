# Dissecting Bit-Level Scaling Laws in Quantizing Vision Generative Models

Coverage | Paper: pp. 1–25 of 25 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 24 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=7X2BFPl18T#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=7X2BFPl18T) · [Chair](https://openreview.net/forum?id=7X2BFPl18T&noteId=otgqHZjcO6) · [Reject](https://openreview.net/forum?id=7X2BFPl18T&noteId=kiyYCL7MuD)

## Which property of a generator predicts tolerance to quantization?

The paper compares ImageNet generation across several sizes of VAR and DiT. For each family the question is whether the savings in precision allow a larger model to improve quality at fixed cost. Section 3 uses parameter count times weight bits for storage, with an extra factor of activation bits for compute. The latter omits how often each parameter is used across tokens and sampling steps. Figures 2–4 report reconstruction error and activation range differences. A lower correlation of loss with injected noise (0.86 versus 0.99, p. 6) can indicate a less linear or less monotone response. It cannot by itself establish a smaller effect.

[QXeS](https://openreview.net/forum?id=7X2BFPl18T&noteId=6UsL2ewkXB) asks the critical question. VAR differs from DiT both in generation process and in whether its intermediate representations are discrete. What happens for continuous autoregression and discrete diffusion? The [authors’ survey](https://openreview.net/forum?id=7X2BFPl18T&noteId=oae5TCV1ki) and [added tests](https://openreview.net/forum?id=7X2BFPl18T&noteId=q57DDX7Ral) break that confounding partway. Continuous MAR behaves more like DiT and discrete LlamaGen more like VAR under PTQ (Appendix C.2, Fig. 17). This is a stronger claim about representation and a weaker one about autoregression. The authors lacked a discrete diffusion series for the fourth comparison. No universal ordering follows.

## A favorable answer on one contribution

The proposed TopKLD distillation loss uses student-weighted reverse KL terms for top candidates and teacher-weighted forward terms for the tail. [gPYq](https://openreview.net/forum?id=7X2BFPl18T&noteId=VnETJ4T60I) treats the scaling observation as intuitive and asks for other losses and a K sweep. Alongside the [model discussion](https://openreview.net/forum?id=7X2BFPl18T&noteId=29Ve3I04DM), [new ablations](https://openreview.net/forum?id=7X2BFPl18T&noteId=n0iDU6dBLk) show W3A16 d30 FID of 2.25 versus 2.51 for Jensen–Shannon and 2.55 for either KL direction. K = 600 gives the lowest reported FID in three columns, while d30 slightly favors 500 (2.24). [gPYq accepts this evidence](https://openreview.net/forum?id=7X2BFPl18T&noteId=Ei6MWkxxkr) and asks about diffusion. [Additional DiT results](https://openreview.net/forum?id=7X2BFPl18T&noteId=vVjp1e2cXt) show ordinary KD-QAT improving W3A16 DiT-XL/2 from 6.34 to 5.12. This comparison leaves the specific contribution of TopKLD on DiT open.

A mathematical caveat survives these gains. As printed, Eq. 7 can reward departing from the teacher. For teacher probabilities (0.8, 0.2), student (0.7, 0.3) and K = 1, both 0.7 log(0.7/0.8) and 0.2 log(0.2/0.3) are negative. Matching the teacher gives zero. Ask how subset masses are handled in code before interpreting this effective objective as a divergence.

[gvub](https://openreview.net/forum?id=7X2BFPl18T&noteId=iURTxuChCJ) requests comparable budgets and overhead. [Revised comparisons](https://openreview.net/forum?id=7X2BFPl18T&noteId=cFrRUuSbEo) clarify the within-family interpretation but GPTQ still beats TopKLD at W8A16 d24, 2.12 versus 2.394. The [timing reply](https://openreview.net/forum?id=7X2BFPl18T&noteId=oTBbrnNdDq) reports A100 numbers without units or matched baseline times. [Deployment claims](https://openreview.net/forum?id=7X2BFPl18T&noteId=KNQURgS75f) remain prospective.

[7XYk](https://openreview.net/forum?id=7X2BFPl18T&noteId=OiBC5ftjBl) asks why quantize small models and where the contribution lies. The [authors defend empirical discovery](https://openreview.net/forum?id=7X2BFPl18T&noteId=JJ02kMpBwg) and [explain the plot](https://openreview.net/forum?id=7X2BFPl18T&noteId=whB9zQE6ZM). Test this defense by predicting the best size and precision at a held-out budget, then measuring actual cost per image. The [chair rejects](https://openreview.net/forum?id=7X2BFPl18T&noteId=otgqHZjcO6), citing insufficient support despite little discussion. Unchanged scores provide limited evidence about which revisions reviewers accepted.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [QXeS](https://openreview.net/forum?id=7X2BFPl18T&noteId=6UsL2ewkXB) | 70 | substantive | Identifies both missing combinations of the mechanism and representation variables. Only one becomes testable in the response. |
| [gPYq](https://openreview.net/forum?id=7X2BFPl18T&noteId=VnETJ4T60I) | 70 | substantive | Names two loss controls, credits the answer and asks a distinct transfer question. The supplied transfer result concerns distillation generally. |
| [gvub](https://openreview.net/forum?id=7X2BFPl18T&noteId=iURTxuChCJ) | 60 | substantive | Links high-precision saturation to the expense of distillation and examines alignment across figures. Matching starting budgets alone would not control actual latency. |
| [7XYk](https://openreview.net/forum?id=7X2BFPl18T&noteId=OiBC5ftjBl) | 50 | mixed | Recognizes ambiguity about the main contribution but gives no criterion by which an empirical finding would count as a result. |

<!-- checked pages=1-25 reviews=all discussion=all -->
