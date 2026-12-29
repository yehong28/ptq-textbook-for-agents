# REVQ — Rotation-Enhanced Product Vector Quantization with Low-Rank Residual Compensation

Coverage | Paper: pp. 1–21 of 21 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 10 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=IwvIHWajmN#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=IwvIHWajmN) · [Chair](https://openreview.net/forum?id=IwvIHWajmN&noteId=mSQnm3xPTj) · [Reject](https://openreview.net/forum?id=IwvIHWajmN&noteId=tGgDeDw91n)

## The training-free row changes the comparison

REVQ fits an orthogonal matrix shared across groups within each projection. It rotates activations and weights together, rounds individual coordinates on dynamic activation and symmetric weight grids, and optimizes rotations and weights blockwise. After freezing these, selected layers get a low-rank correction initialized by regression against the effect of upstream input error (Equations 3–15, pp. 4–6, derivation pp. 14–15, Algorithm 1, p. 16). For a square layer, rank one in each of two Haar bands uses about 3d parameters to SVD’s 2d for rank one overall (pp. 18–19).

On ImageNet ViT-S, W3A3 rises from 54.33% to 69.97% with joint training (Table 2, p. 7). At W4A4, direct rounding already reaches 79.23%, training weights alone reaches 79.92% and joint training reaches 80.00% (Table 10, p. 18). This matters when the strongest external ViT-S number in Table 3 is 65.05%.

## Three ways to isolate the gain

[7td3](https://openreview.net/forum?id=IwvIHWajmN&noteId=3HKHhNvmPu) spots this last comparison and questions attributing the gap to rotation. The [group-32 reruns](https://openreview.net/forum?id=IwvIHWajmN&noteId=lwBbvsITRq) bring FIMA-Q to 78.02 and GPLQ to 77.44. REVQ still leads, though even its untrained row exceeds those adapted baselines. The reviewer also questions beating full precision after extra CIFAR training. The [matched-budget reply](https://openreview.net/forum?id=IwvIHWajmN&noteId=DYFvkaPW2z) retains a 0.24-point Swin-T advantage while dropping the general superiority claim. It distinguishes the correction from SVDQuant and ResQ and describes separate activation and weight rotations. All experiments used tied rotations. [Timing online transformations](https://openreview.net/forum?id=IwvIHWajmN&noteId=WDAPlp32fl) shows their cost alongside FP16 matrix products.

[GRrT](https://openreview.net/forum?id=IwvIHWajmN&noteId=WyiBrZU7Ya) asks whether more correction parameters explain Haar's gains. The [three-seed ViT-S comparison](https://openreview.net/forum?id=IwvIHWajmN&noteId=Df1U5hv2gG) gives 80.010 after stage one, 80.017 after continued training, 80.103 with rank-two SVD and 80.133 with Haar at similar parameter counts to rank-two SVD. Removing clean-target supervision costs Haar 0.107 points, more than the gap between decompositions. A [LoRA control remains missing](https://openreview.net/forum?id=IwvIHWajmN&noteId=3bUAGQrHpM). The [additional GPT-2 test](https://openreview.net/forum?id=IwvIHWajmN&noteId=DAteArLCA8) uses weight-only distillation, leaving joint low-bit language modeling open.

[3pNx](https://openreview.net/forum?id=IwvIHWajmN&noteId=UjVg91rzJt) challenges the first-order approximation, comparison budgets and the absence of stage two in headline tables. The authors [compare rotations](https://openreview.net/forum?id=IwvIHWajmN&noteId=ei8Gf49WD2), confirm [implicit grids and negative W3A3 correction gains](https://openreview.net/forum?id=IwvIHWajmN&noteId=rTUhc3rjct), then [try fitting the full output error](https://openreview.net/forum?id=IwvIHWajmN&noteId=kkE9wRjcX2). At W4A4 this lifts ViT-S from 80.11 to 80.20 and ViT-B from 84.35 to 84.40. At W3A3 omitted terms reach 21.3% of the first-order norm yet dropping them changes squared error by only −0.65%. Cancellation can hide a substantial directional discrepancy. The improved target still needs a W3A3 test.

## Compare the smallest useful intervention

[One seed’s group-size sweep](https://openreview.net/forum?id=IwvIHWajmN&noteId=Y9zKNO6zKg) changes stage-one ViT-S by over a point between 16 and 64. Include these simpler alternatives at matched storage. Rank-one SVD costs 4.97 bits per full-model parameter and the fake-quantized implementation achieves 61% of FP16 throughput at batch 32. Native INT4 remains untested. The [chair](https://openreview.net/forum?id=IwvIHWajmN&noteId=mSQnm3xPTj) gives no specific reason for [rejection](https://openreview.net/forum?id=IwvIHWajmN&noteId=tGgDeDw91n). Tables 14 and 16 belong to the reported revision. The archived appendix ends with examples on p. 21. Authors disclose AI language and coding assistance (p. 10).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [3pNx](https://openreview.net/forum?id=IwvIHWajmN&noteId=UjVg91rzJt) | 70 | substantive | Turns the first-order omission and competing error trends into a direct alternative target, then asks for complete costs. The resulting test covers only two four-bit examples. |
| [GRrT](https://openreview.net/forum?id=IwvIHWajmN&noteId=WyiBrZU7Ya) | 70 | substantive | Traces nominal rank through both Haar bands and asks to isolate the clean target from added capacity. The concern about codebook lookup assumes a different implementation. |
| [7td3](https://openreview.net/forum?id=IwvIHWajmN&noteId=3HKHhNvmPu) | 70 | substantive | Compares the untrained row against external baselines and checks CIFAR adaptation. Declaring no measurable compensation effect goes beyond the initial evidence. |

<!-- checked pages=1-21 reviews=all discussion=all -->
