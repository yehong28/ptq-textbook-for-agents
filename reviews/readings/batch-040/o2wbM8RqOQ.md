# CroGen — Probing Spatial Control at Extreme Target Densities in Image Generation

Coverage | Paper: pp. 1–12 of 12 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=o2wbM8RqOQ#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=o2wbM8RqOQ) · [Chair](https://openreview.net/forum?id=o2wbM8RqOQ&noteId=Qtr9EGXYlo) · [Reject](https://openreview.net/forum?id=o2wbM8RqOQ&noteId=skg6Pp30QH)

## Is the evaluator overloaded too?

CroGen studies what happens when a plausible image must also place hundreds of heads at specified points. Each pixel stores a quantized **unsigned** distance to the nearest point, with fine intervals near targets. Packing a patch into channels preserves its discrete values. A learned linear map adds the packed condition to image embeddings (Equations 1–4, pp. 4–5). Packing alone is invertible. Distance quantization and learned fusion offer no comparable guarantee.

Table 4 (p. 8) provides the strongest reason to care about density. From 100–299 to 700–1,000 targets, precision falls by 15.6 points for OminiControl and 9.7 for CroGen. The difference grows from 0.3 to 6.2. The sparse bin scores lower than the 100–299 bin for both methods, so the trend describes the crowded end. Synthetic training data also transfer to counting real crowds, with MAE 73.5 versus 82.0 for the closest competitor (Table 1, p. 7).

## Three different doubts about that curve

[6mii](https://openreview.net/forum?id=o2wbM8RqOQ&noteId=HfHjpoAWB5) predicts P2PNet itself becomes less reliable with crowd size. A useful calibration would measure localization error on real annotated images by density and check paired differences between generators against blind manual matches on a sample. A common detector can still respond differently to methods that render adjacent faces differently. The downstream counter also uses P2PNet, although its real-image test supplies a separate endpoint. The reviewer further questions task demand, sparse failures, imbalance, transfer, thresholds, other injection methods and quality metrics. CLIP-I measures reference similarity. With 2,341 validation references, uncertainty matters for FID differences of 0.6. The reviewer’s 10,000-image cutoff is no demonstrated reliability guarantee. Sections 3.1 and 4.1–4.2 actually give splits, training and evaluator details, though distance thresholds and point matching remain underspecified.

[K3ye](https://openreview.net/forum?id=o2wbM8RqOQ&noteId=p59IFwEwpx) distinguishes genuinely held-out layouts from the 5,000 perturbed mosaics of training conditions used for spatial evaluation (p. 6). Held-out quality comparisons cannot fill that gap. The review requests original-image split checks, DenseControl and general-purpose generators with their conditioning interfaces documented.

[m76x](https://openreview.net/forum?id=o2wbM8RqOQ&noteId=daqRCS0UVZ) credits practical gains but sees insufficient insight into necessity or transfer beyond crowds. The reviewer calls the field signed in error. The sharper concern is visible in Table 3. Replacing point maps with distances increases F1 from 59.0 to 59.6, followed by 65.4 with packing. Packing the original point maps would complete the two-by-two comparison. Without that cell, the contribution of distance quantization under the final injection scheme remains unknown.

The [chair rejects](https://openreview.net/forum?id=o2wbM8RqOQ&noteId=Qtr9EGXYlo) citing scope and novelty and confirms no rebuttal. Page 10 limits declared AI use to polishing, while pp. 4 and 6 separately describe Qwen-generated prompts for data construction and evaluation. Both roles matter for reproducibility.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [K3ye](https://openreview.net/forum?id=o2wbM8RqOQ&noteId=p59IFwEwpx) | 60 | substantive | Identifies the split between validation quality and training-layout alignment and anticipates incompatible input formats. The requested outside models lack a common protocol. |
| [6mii](https://openreview.net/forum?id=o2wbM8RqOQ&noteId=HfHjpoAWB5) | 70 | mixed | Predicts detector error growth along the paper’s independent variable and asks which transformations lose information. Overlooks documented training details and asserts an unsupported FID sample cutoff. |
| [m76x](https://openreview.net/forum?id=o2wbM8RqOQ&noteId=daqRCS0UVZ) | 60 | mixed | Distinguishes practical placement gains from causal necessity and quantifies the smaller quality differences. Misidentifies the field and proposes no precise discriminator. |

<!-- checked pages=1-12 reviews=all discussion=all -->
