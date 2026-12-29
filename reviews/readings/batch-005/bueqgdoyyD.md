# Forgetting That Sticks — Quantization-Permanent Unlearning via Circuit Attribution

Coverage | Paper: pp. 1–35 of 35 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 8 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=bueqgdoyyD#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=bueqgdoyyD) · [Chair](https://openreview.net/forum?id=bueqgdoyyD&noteId=wkjgjjJU4r) · [Reject](https://openreview.net/forum?id=bueqgdoyyD&noteId=H3g9IuKefz)

## A stable edit can still be a poor edit

MANSU aims to reduce performance on a forget set while protecting utility through subsequent NF4 quantization. It selects a few MLP layers by attribution, masks coordinates sensitive to retained examples, anchors predictions to the original model on retained data, then enlarges small nonzero updates after training (pp. 4–6). The stability measure subtracts BF16 forget accuracy from NF4 forget accuracy. A negative number means the score fell further. A model that learned little to begin with can also look stable.

On Llama-3.1-8B, Table 2 (p. 8) gives MANSU 43% before quantization and 39% after on WMDP-bio, with 57.3% MMLU. Global gradient ascent goes from 26% to 31%, with 23.5% MMLU. Thus the method with the worse stability score finishes with lower target accuracy. This is a reason to compare the entire forgetting–retention trade-off.

## The exceptions tell us more than the average

[NkrY](https://openreview.net/forum?id=bueqgdoyyD&noteId=60xNEc83Qs) noticed that the baseline retains roughly 90% of its original measured reduction relative to the 76.3% BF16 starting point, despite updates far below the proposed floor. The [authors’ new audit](https://openreview.net/forum?id=bueqgdoyyD&noteId=vmj1xM2Rb4) finds 3,637 code changes among 219,361,023 updated parameters. They suggest that some modules left in BF16 could contribute. No experiment apportions the effect. There is also no quantized unedited control in Table 2 to establish how the transformation itself changes the score. RMU remains absent. The [split-half check](https://openreview.net/forum?id=bueqgdoyyD&noteId=LzbAYYiyg7) reports differences up to six points. It supplies no paired interval for the four-point change.

The same reply correctly reconciles MANSU’s 0.591 MMLU on MUSE with 0.573 on WMDP-bio. This leaves a separate discrepancy. The Llama-3.1-8B SimNPO bio row gives MMLU 0.295 in Table 2 and 0.553 in Table 12 (p. 28), despite p. 30 identifying the main and sweep cells as shared.

[WwQr](https://openreview.net/forum?id=bueqgdoyyD&noteId=M6GlIEcB0Z) asked what the propositions, diagram and limitations meant. The [authors](https://openreview.net/forum?id=bueqgdoyyD&noteId=kNa0Vviycm) distinguish equal allocation from a worst-case bound and observe that an exact restricted null-space update makes the quadratic term vanish regardless of Hessian sign. The actual diagonal mask fails the small-error premise in Table 4 (p. 18). Likewise the floor uses 0.704 times minimum level spacing. Appendix D.4 (p. 19) explicitly disclaims a universal crossing guarantee even at unit multiplier, contradicting the Table 18 caption (p. 32). The code changes in Table 6 and probe shifts on p. 34 remain observations. They cannot certify deletion.

## The asymmetry the rebuttal confirmed

[7vma](https://openreview.net/forum?id=bueqgdoyyD&noteId=UotADIqrpf) challenged selection, tuning and the emphasis on the gap. Contrary to pp. 5 and 16, the [authors](https://openreview.net/forum?id=bueqgdoyyD&noteId=wJgh1AC2BT) say only an MMLU threshold controlled stopping. Those same questions contributed to reported utility, and competing methods lacked that stop or a compensating tuning sweep. The independent check in Appendix J (p. 26) gives 47–49% MMLU on a reconstructed evaluation, with checkpoint equivalence uncertain. The [reviewer held the score](https://openreview.net/forum?id=bueqgdoyyD&noteId=SlYGGten8l) and the [chair](https://openreview.net/forum?id=bueqgdoyyD&noteId=wkjgjjJU4r) highlighted this asymmetric selection and unexplained baseline. Give every method the same utility target and search budget, freeze the checkpoints and compare post-quantization endpoints on untouched data.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [WwQr](https://openreview.net/forum?id=bueqgdoyyD&noteId=M6GlIEcB0Z) | 50 | mixed | Raises unclear propositions and limitations. Criticism of author AI use does not identify the reviewer's process. |
| [NkrY](https://openreview.net/forum?id=bueqgdoyyD&noteId=60xNEc83Qs) | 70 | substantive | Reconstructs the fraction of the original measured reduction retained by the baseline despite sub-grid updates. |
| [7vma](https://openreview.net/forum?id=bueqgdoyyD&noteId=UotADIqrpf) | 70 | substantive | Challenges the model-selection rule and the highlighted gap, eliciting a stopping condition inconsistent with the text. |

<!-- checked pages=1-35 reviews=all discussion=all -->
