# DGC | Carry the ablation through to the downstream decision

[Submission](https://openreview.net/pdf?id=vrUqxxnU9A#page=1) · [Rejected](https://openreview.net/forum?id=vrUqxxnU9A&noteId=wJrIcci3Q5) · 19 extracted pages

For a labeling budget, [DGC](https://openreview.net/pdf?id=vrUqxxnU9A#page=5) learns factorized softly quantized codes from unlabeled images and rewards sparsely covered bins. [Table 2](https://openreview.net/pdf?id=vrUqxxnU9A#page=7) moves Shapes3D disentanglement DCI from .3486 to .7007 with factorization and to .9028 with quantization. [Table 3](https://openreview.net/pdf?id=vrUqxxnU9A#page=8) reports .6573 CIFAR-10 accuracy at 10% versus .5439 for SAAL. [AxzS](https://openreview.net/forum?id=vrUqxxnU9A&noteId=gM3pYhz9yH) asks what links these tables. Re-run the representation ablation on the target pool and carry each variant through to label selection and classification. [ij42](https://openreview.net/forum?id=vrUqxxnU9A&noteId=E3i3QTMkpo) supplies the other direction. Use CoreSet on the same codes and repeat both rules on a common alternative representation. Include random choice and identical seed indices. A better representation may help an old selector equally.

[Equations 2–5](https://openreview.net/pdf?id=vrUqxxnU9A#page=4) reward distinct occupied bins scaled by attribute entropy. [Algorithm 1](https://openreview.net/pdf?id=vrUqxxnU9A#page=15) awards even a second visit 1/2 before averaging, with no entropy weight. Hold the budget fixed and compare actual candidate rankings. Also check the entropy sign. For a normalized density on [0,1], differential entropy cannot exceed zero, so multiplying by larger coverage need not increase the displayed objective. These checks are ours.

[5taV](https://openreview.net/forum?id=vrUqxxnU9A&noteId=OaqA0k4XTL) and [BeTr](https://openreview.net/forum?id=vrUqxxnU9A&noteId=niIUe6kq5B) ask for matched and transferred selectors. [Figure 5](https://openreview.net/pdf?id=vrUqxxnU9A#page=9) mentions one backbone in the text and multiple in the caption. [Appendix A.4](https://openreview.net/pdf?id=vrUqxxnU9A#page=17) averages seeds before taking dispersion across architectures. That dispersion cannot measure stability to different initial subsets. The [chair](https://openreview.net/forum?id=vrUqxxnU9A&noteId=8Cjw0gqgai) prefers the narrower cross-architecture framing and records no rebuttal.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [5taV](https://openreview.net/forum?id=vrUqxxnU9A&noteId=OaqA0k4XTL) | 70 | substantive | Checks the apparent 8% versus 15% discrepancy across panels and suggests a matched diagonal comparison. Protocols may differ. |
| [BeTr](https://openreview.net/forum?id=vrUqxxnU9A&noteId=niIUe6kq5B) | 70 | substantive | Reconstructs the baseline handicap and identifies separate tests for reuse across models and tasks. No new runs. |
| [AxzS](https://openreview.net/forum?id=vrUqxxnU9A&noteId=gM3pYhz9yH) | 70 | substantive | Carries Table 2 interventions forward to the missing Table 3 endpoints. Mislabels prior approaches in the motivation critique. |
| [ij42](https://openreview.net/forum?id=vrUqxxnU9A&noteId=E3i3QTMkpo) | 70 | substantive | Notices unequal-looking seed scores and proposes reusing CoreSet on the proposed codes. Missing cells complicate the first inference. |

<!-- checked pages=1-19 reviews=all discussion=all -->
