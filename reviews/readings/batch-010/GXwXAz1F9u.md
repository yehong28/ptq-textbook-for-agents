# Temporal Structure in Contrastive EEG Representation Learning — A Controlled Study for Obstructive Sleep Apnea Detection

Coverage | Paper: pp. 1–12, all extracted text including references, appendices and tables. The chair describes discussion absent from this archive | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · GXwXAz1F9u](https://openreview.net/pdf?id=GXwXAz1F9u) · [Reject](https://openreview.net/forum?id=GXwXAz1F9u&noteId=vYDksVrMSW)

## Ask whether the metric could have been observed

[Equations 2–4, pp. 3–4](https://openreview.net/pdf?id=GXwXAz1F9u#page=4) retain an augmented positive and full-strength cross-patient negatives while down-weighting nearby windows from one patient. The scientific question is whether suppressing this particular source of false negatives improves a frozen EEG representation. The test trains an encoder on 66 subjects, selects with 22, and averages window-level predictions within 23 held-out patients. A separate compression exercise claims a static W8A8 encoder goes from 0.54 to 0.16 MB while AUROC moves only from 0.7667 to 0.7611 [Table 11, p. 11](https://openreview.net/pdf?id=GXwXAz1F9u#page=11).

That last number fails a cheap audit. With eight positives and fifteen negatives, a conventional unweighted empirical AUROC compares 120 pairs. Credit a win as one and a tie as half. Every possible score must be an integer multiple of 1/240. The values around 0.7611 are 182/240 = 0.75833 and 183/240 = 0.76250. Neither rounds to 0.7611. An average over runs or a differently weighted statistic could leave this grid. The paper describes a single patient-level test split, so ask for the aggregation rule and the prediction vector before interpreting the claimed loss.

## What the reviewers reconstructed

- [NcXz](https://openreview.net/forum?id=GXwXAz1F9u&noteId=U1tgwN87tc) credited the patient separation plan, shared encoder and released predictions, then performed the arithmetic check above. The reviewer reports byte-identical encoder files within each nominal five-seed series, a hard-coded pretraining seed, several incompatible seed-42 results, a changed positive-term denominator and no artifact supporting the reported external transfer. The implementation audit reportedly described dynamic weight-only quantization, in conflict with Appendix E. Age alone reportedly achieved about 0.83 AUROC. Additional concerns included untranslated temporal scale, no direct false-negative check, prior negative reweighting, missing spectral, supervised and pretrained baselines and no unlabeled cohort beyond the probe subjects. The requested tests included a denominator-only condition, larger pretraining, repeated patient splits and covariate controls.
- [iMXx](https://openreview.net/forum?id=GXwXAz1F9u&noteId=GazoKoiVzK) questioned the exact prediction target, missing threshold, relationship of EEG to the intended endpoint, small cohort, absent sleep-model comparisons and the relevance of compression to a loss-function claim. SHHS lacks a vanilla baseline. The significance criticism needs precision. [Table 7, p. 9](https://openreview.net/pdf?id=GXwXAz1F9u#page=9) does report one AUROC p-value of 0.0455, conditional on the chosen run. It cannot resolve run selection or pretraining variability.
- [PfYL](https://openreview.net/forum?id=GXwXAz1F9u&noteId=lfPhTgIM95) objected that repeated headlines and disclaimers obscured the actual contribution and which experiments were regenerated. The paper reports +0.225 AUROC on the highlighted run against +0.035 ± 0.160 across nominal seeds, winning two of five [§5.2, p. 5](https://openreview.net/pdf?id=GXwXAz1F9u#page=5). [Table 1](https://openreview.net/pdf?id=GXwXAz1F9u#page=5) and [Table 8](https://openreview.net/pdf?id=GXwXAz1F9u#page=10) give A3 at seed 42 as 0.7250 and 0.5917. The exponential kernel results likewise differ from the nominal A1 series. [Appendix D](https://openreview.net/pdf?id=GXwXAz1F9u#page=10) acknowledges duplicated checkpoints while claiming a separate downstream audit.

## What survives

[The chair](https://openreview.net/forum?id=GXwXAz1F9u&noteId=zbMxVCx5Df) reports that the authors withdrew attribution to temporal weighting, pretraining robustness, SHHS transfer, INT8 results and unsupported regenerated-checkpoint findings. The archived notes contain no direct rebuttal or reviewer follow-ups. The account of withdrawals and unchanged ratings comes from the chair. The supplementary files described by NcXz were not independently checked here. The arithmetic and table discrepancies can be checked from the manuscript itself.

Keep the question as an experimental proposal. Cross inclusion of the positive in the denominator with temporal weighting on or off. Verify the actual number of affected within-patient pairs in each batch. Track encoder identity independently from probe seed, fold and preprocessing version. Regenerate metrics from patient-level predictions and require the compressed model's scores to pass the same checks before appealing to cosine similarity or file size.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [NcXz](https://openreview.net/forum?id=GXwXAz1F9u&noteId=U1tgwN87tc) | 80 | substantive | Reconstructs the discrete AUROC grid and reports a checkpoint and seed audit. The arithmetic is verifiable independently even though the artifact trail is incomplete. |
| [iMXx](https://openreview.net/forum?id=GXwXAz1F9u&noteId=GazoKoiVzK) | 60 | mixed | Separates task definition from model compression, but overstates the absence of significance testing. |
| [PfYL](https://openreview.net/forum?id=GXwXAz1F9u&noteId=lfPhTgIM95) | 70 | substantive | Traces incompatible results across tables and questions which runs were regenerated. The reviewer cannot resolve provenance of the checkpoints. |

<!-- checked pages=1-12 reviews=all discussion=all -->
