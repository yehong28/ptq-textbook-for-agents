# ZeroP — Zero-Shot Quantization via Proxy Data

Coverage | Paper: pp. 1–13 of 13 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 5/5 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=lEmm0hYA2u#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=lEmm0hYA2u) · [Chair](https://openreview.net/forum?id=lEmm0hYA2u&noteId=x8HXiJnvFV) · [Reject](https://openreview.net/forum?id=lEmm0hYA2u&noteId=qaWc58ajX2)

Also checked the entire text of the separate [supplement, printed pp. 14–27](https://openreview.net/attachment?id=lEmm0hYA2u&name=supplementary_material), including references. Figures are represented by captions. Two-column tables sometimes run together.

## Which comparison measures the value of selecting data?

ZeroP assumes the original training corpus is unavailable, allows public photographs, and acknowledges possible overlap with the original data (p. 3). The authors compare the means and variances induced by 1,024 samples per candidate to a teacher's batch normalization statistics. They rank 16 candidates and train a quantized network with half generated and half selected examples by default (Eqs. 5–6 and §4.1.2, pp. 5–7).

Four-bit MobileNetV1 on ImageNet gives three different answers to how much COCO helps (Tables 1–3, pp. 6 and 8).

- Against the same recipe using only synthetic inputs, 59.38 minus 43.31 gives 16.07 points.
- Against HAST, the strongest synthetic comparator, the margin is 1.68.
- Against the next closest candidate, PASCAL VOC, it is 0.26. The batch statistics distances differ by only 0.01.

The first result measures replacing data. The second measures competitiveness. The third suggests little penalty for choosing another plausible photographic source. For MobileNetV2, the synthetic reference changes from 66.22 in Table 1 to 63.70 in Tables 2–3 despite the identical COCO result. Reconcile those runs before attributing a precise gain.

## A competing selector and an unexpected control

[qH2g](https://openreview.net/forum?id=lEmm0hYA2u&noteId=s1wxSgzuJu) points to a 2021 cross-domain calibration workshop paper absent from the bibliography. The shared idea warrants a comparison even if calibration and fine-tuning differ. [FpNc](https://openreview.net/forum?id=lEmm0hYA2u&noteId=QptoIHh4kS) points to two open-world distillation methods and asks about the number of examples. The default mixes inputs, so the reviewer's description as substitution goes too far. Yet [supplement §B.3.2, Tables 7–8](https://openreview.net/attachment?id=lEmm0hYA2u&name=supplementary_material#page=6) makes the stronger possibility credible. Four-bit ZeroP ResNet-50 reaches 72.83 with only COCO versus 72.17 with a mixture. IntraQ favors the mixture, 70.88 versus 69.86 with COCO alone. Table 9 changes resolution, leaving unique image count open.

[7Mby](https://openreview.net/forum?id=lEmm0hYA2u&noteId=8tzFEYakSn) proposes using class names to retrieve individual samples, addressing networks without batch normalization. Class indices alone would not supply those names. Compare selectors on a common, deduplicated pool with equal resolution, image budgets and training steps. Declare which methods can access class names and include a random photographic draw. [MuxB](https://openreview.net/forum?id=lEmm0hYA2u&noteId=yJRf5EDNzE) asks how screening time compares with training, whether other tasks transfer and whether binary or two-bit models benefit. [AkjD](https://openreview.net/forum?id=lEmm0hYA2u&noteId=RWjCeLGr5I) favors acceptance while asking about other widths. Table 3 already covers three bits on CIFAR. The [chair](https://openreview.net/forum?id=lEmm0hYA2u&noteId=x8HXiJnvFV) reports four reviews and no rebuttal. The archive contains five official reviews, one favorable, with no replies to settle the comparisons.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [qH2g](https://openreview.net/forum?id=lEmm0hYA2u&noteId=s1wxSgzuJu) | 60 | substantive | Identifies a close calibration precedent. Treating the selector as the sole difference overlooks fine-tuning. |
| [FpNc](https://openreview.net/forum?id=lEmm0hYA2u&noteId=QptoIHh4kS) | 60 | mixed | Connects proxy access to distillation and asks about data volume. Assumes transfer and misses the default mixture. |
| [7Mby](https://openreview.net/forum?id=lEmm0hYA2u&noteId=8tzFEYakSn) | 70 | substantive | Turns the batch normalization constraint into an alternative sample-level rule. The extra semantic information may be unavailable. |
| [MuxB](https://openreview.net/forum?id=lEmm0hYA2u&noteId=yJRf5EDNzE) | 50 | mixed | Asks for selection cost relative to training and much lower precision. Gives little evidence that screening would dominate. |
| [AkjD](https://openreview.net/forum?id=lEmm0hYA2u&noteId=RWjCeLGr5I) | 50 | superficial | Repeats the precision concern without addressing the existing three-bit results or selecting a discriminating alternative. |

<!-- checked pages=1-13 reviews=all discussion=all -->
