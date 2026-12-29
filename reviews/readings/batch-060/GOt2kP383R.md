# Overcoming Distribution Mismatch in Quantizing Image Super-Resolution Networks

Coverage | Paper: pp. 1–12 of 12 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 9 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=GOt2kP383R#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=GOt2kP383R) · [Chair](https://openreview.net/forum?id=GOt2kP383R&noteId=oPMMoRgZCF) · [Reject](https://openreview.net/forum?id=GOt2kP383R&noteId=wqwf4FZIzH)

The archived PDF ends with references. The separate supplement cited for training settings, Tables S1–S2 and further examples was unavailable. The [overview](https://openreview.net/forum?id=GOt2kP383R&noteId=AP51dxfKVt) distinguishes those tables from added mismatch and gradient analyses.

## What exactly needs to become more uniform?

Training with a shared activation range penalizes channels whose useful signals occupy different regions of that range. ODM targets the high-level feature extractor in a super-resolution network. It shrinks the overall activation standard deviation only on parameters whose regularizer gradient agrees in sign with reconstruction. It also learns four-bit channel shifts and scales, separately selecting the top 30% of layers by dispersion of channel means and of channel standard deviations (§3, pp. 4–6, Algorithm 1). These transformations precede layer-wise quantization.

[Bh7W](https://openreview.net/forum?id=GOt2kP383R&noteId=0N9alBvit4) mistakes that last step for channel-wise quantization, yet suggests the best experiment. Why penalize variation within channels if the nuisance is separation between their means? Total variance contains both components. The [reply, Table R4](https://openreview.net/forum?id=GOt2kP383R&noteId=iC90HM9JE5), replaces the penalty with the standard deviation of channel means. All four results improve by 0.02–0.06 dB. The differences lack uncertainty estimates, but the more selective objective deserves a direct test of detail preservation.

## Why a large independent gain can become a small conditional gain

Table 5, p. 9 gives 29.51 dB for PAMS, 31.08 with direct regularization, 31.31 with the cooperative version, 31.40 with offsets alone and 31.49 together. The replies' standalone gains of 0.8 and 0.9 dB differ from the printed differences of 1.80 and 1.89. Their conditional gains of 0.09 and 0.18 are accurate. [v9HR](https://openreview.net/forum?id=GOt2kP383R&noteId=sMTF8F76Sq) asks how conflict is counted and whether the offsets escape the regularizer. The [authors](https://openreview.net/forum?id=GOt2kP383R&noteId=0S8tVtbOcA) confirm joint training, define the sign disagreement fraction and test cosine weighting. Results differ by at most 0.04 dB. [v9HR closes the issue](https://openreview.net/forum?id=GOt2kP383R&noteId=vT1jXdxqzC).

[p2GR](https://openreview.net/forum?id=GOt2kP383R&noteId=iwIynjvcBf) questions task specificity, DAQ reproduction, models, scales and component isolation. The [reply](https://openreview.net/forum?id=GOt2kP383R&noteId=jJGIO3gNuB) and [follow-up](https://openreview.net/forum?id=GOt2kP383R&noteId=RLqh2xGt70) explain the 16-block versus 32-block EDSR discrepancy and point to existing ablation (b). Comparing raw feature variances across datasets and architectures in R2 still confounds activation scale and task. [Yy9i](https://openreview.net/forum?id=GOt2kP383R&noteId=Ie8RcF8qwG) separates storage, BitOPs and training budgets. The [reply](https://openreview.net/forum?id=GOt2kP383R&noteId=tZoKcwY0fh) reports about four hours for both ODM and DDTB and a storage advantage at similar BitOPs. ODM leads Urban100 at 60 and 300 epochs, although DAQ and DDTB exchange places in R1.

The [chair](https://openreview.net/forum?id=GOt2kP383R&noteId=oPMMoRgZCF) accepts the competitiveness and doubts how much both components are needed. Test the interaction across layers stratified by between-channel variation. If either remedy alone fixes the same high-mismatch layers, deploy the cheaper one there and examine the residual failures separately.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [Bh7W](https://openreview.net/forum?id=GOt2kP383R&noteId=0N9alBvit4) | 70 | substantive | Derives a better targeted penalty and elicits a direct test despite misreading the quantization granularity. |
| [v9HR](https://openreview.net/forum?id=GOt2kP383R&noteId=sMTF8F76Sq) | 60 | substantive | Connects gradient conflict and offsets and acknowledges the reply. Offers little scrutiny of small differences. |
| [p2GR](https://openreview.net/forum?id=GOt2kP383R&noteId=iwIynjvcBf) | 60 | mixed | Catches a genuine backbone mismatch but asks for an existing ablation and dismisses a component on conditional gain alone. |
| [Yy9i](https://openreview.net/forum?id=GOt2kP383R&noteId=Ie8RcF8qwG) | 70 | substantive | Audits different cost axes in Table 4 and elicits a useful budget test. Individual optimal schedules remain unknown. |

<!-- checked pages=1-12 reviews=all discussion=all -->
