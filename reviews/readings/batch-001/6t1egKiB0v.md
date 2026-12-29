# Quantization-Induced Decision Changes Have Regime-Dependent Intervention Spectra

Coverage | Paper: pp. 1–44 of 44 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision. No archived author replies or reviewer follow-ups

[Manuscript](https://openreview.net/pdf?id=6t1egKiB0v#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=6t1egKiB0v) · [Chair](https://openreview.net/forum?id=6t1egKiB0v&noteId=kICVjYy0ko) · [Reject](https://openreview.net/forum?id=6t1egKiB0v&noteId=Iuex4v3fON)

## A local binary decision need not share an axis with the next one

Full-vocabulary AWQ loses only 0.16 percentage points of next-token accuracy while changing 11.89% of decisions. Nearly half the changes replace one wrong token with another (Table 1, p. 7). The authors ask whether the state differences that move such decisions act along a few common directions.

For each held-out example, they project the difference between full-precision and quantized residual states onto progressively longer prefixes of a shared basis. They add the projection to the quantized state and check whether the original full-precision prediction returns, even if wrong. The basis comes from **full-precision states** on other folds, centered by task, ordered by pooled variance and filtered for support across tasks. The paired difference supplies the coefficients for that example (§3 and Appendix A.2, pp. 3–5, 15–16). This is a diagnostic requiring both models.

At the last block input, the first 16 directions achieve 91.8–92.1% of the complete supported-space transfer rate on fixed-choice labels and 12.6–15.1% on teacher-forced vocabulary decisions (Table 3, p. 9). For GPTQ the complete rates are 86.26% and 69.95% of disagreements (p. 22). Success sets can change as directions are added. In fixed choice, 3.06% of disagreements transfer only at rank 16 and 9.90% only at the endpoint when comparing those two settings (Table C.16, p. 44). A ratio of rates cannot tell us which predictions came back.

## Three interpretations worth separating

- [xbR5](https://openreview.net/forum?id=6t1egKiB0v&noteId=PLTVl0sYet) asked whether repeatedly choosing the same few label tokens explains the concentration. The paper already restricts vocabulary decisions to two candidates, lowering the number of options while retaining different tokens across rows. Coverage barely moves from 14.36% to 14.42% (Table C.11, p. 38). Reusing a token correlates with stronger alignment between axes (Table C.15, p. 43). This supports the reviewer’s distinction between candidate count and candidate identity. The reviewer also proposed sparsity and earlier layers. Three sampled depths already show weaker early directional advantages (pp. 22–23, 33). The review’s summary misplaces PCA on the differences.
- [zPbE](https://openreview.net/forum?id=6t1egKiB0v&noteId=2DTnWz4uZ6) questioned novelty beyond known disagreement, the similar results across quantizers and generalization to rotations and cache quantization. Their strongest objection is basis choice. At equal rank and patch norm, Fisher directions raise GPTQ full-vocabulary transfer from 10.08% to 24.46% (Table C.12, p. 41). This changes the subspace itself. A complete alternative curve remains missing.
- [evi6](https://openreview.net/forum?id=6t1egKiB0v&noteId=CfSrASdDRk) wanted quantized-versus-quantized disagreement across calibration sets and full-precision disagreement across execution settings. Figure B.5 compares each quantized run to full precision. Two identical disagreement rates can involve disjoint examples. The reviewer also requested generated answers, practical implications, clearer prose and prior work attribution, and raised disclosure and anonymization concerns about supplementary files outside this reading.

## What would resolve the rejection?

The [chair](https://openreview.net/forum?id=6t1egKiB0v&noteId=kICVjYy0ko) prioritized the joint change of question set and answer format. Keep each question and its options fixed. Compare shared labels with per-example labels matched for tokenization and frequency. Report unperturbed accuracy and margins as well as disagreement and transfer. Cross that comparison with a sparsity perturbation of comparable disagreement. A contrast following label reuse across both perturbations would support a broader explanation about the readout.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [zPbE](https://openreview.net/forum?id=6t1egKiB0v&noteId=2DTnWz4uZ6) | 60 | substantive | Questions whether the effect depends on basis choice. Requests for additional quantizers alone would provide weaker evidence. |
| [xbR5](https://openreview.net/forum?id=6t1egKiB0v&noteId=PLTVl0sYet) | 70 | substantive | Proposes repeated label-token identities as an alternative explanation. This can be isolated even within the two-candidate task. |
| [evi6](https://openreview.net/forum?id=6t1egKiB0v&noteId=CfSrASdDRk) | 70 | substantive | Distinguishes pairwise calibration disagreement from distances to a shared reference and adds an execution-noise control. |

<!-- checked pages=1-44 reviews=all discussion=all -->
