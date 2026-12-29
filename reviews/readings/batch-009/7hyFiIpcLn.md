# ResponseScope — Measuring Finite-Response Distortion in Compressed Models

Coverage | Paper: pp. 1–59 of 59 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=7hyFiIpcLn#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=7hyFiIpcLn) · [Chair](https://openreview.net/forum?id=7hyFiIpcLn&noteId=sBrV30reDR) · [Reject](https://openreview.net/forum?id=7hyFiIpcLn&noteId=uGoWomamnk)

## Matching a change leaves the starting point free

ResponseScope measures whether a student responds like its teacher when the input changes in a way expected to preserve the label. Subtract each model’s centered logits before a transformation from its logits afterward. Difference the two responses, normalize by the teacher response magnitude with a training-derived floor, then apply a robust loss (Eqs. 2–6, p. 3). Pairing retains information that two separate average errors discard. In the small controlled example on pp. 28–29, adding 12 to a single class logit at both endpoints preserves the response exactly while destroying much of the utility. A clean endpoint anchor therefore has a separate job.

[9y7o](https://openreview.net/forum?id=7hyFiIpcLn&noteId=YqoObEeRhX) finds the acronyms, anchors and recovery motivation hard to follow and questions transfer from classification to contemporary foundation models. The paper actually asks three distinct practical questions.

- **Which layers merit protection before recovery?** Combine teacher response sensitivity with local compression error. At one quarter of the original footprint, targeted protection reportedly improves utility by 1.91 points against 1.08 for choosing by activation error (p. 27, Table 22).
- **Which already compressed candidate should we choose?** Train a predictor with one dataset held out at a time. On the six-task benchmark, adding the response score to matched descriptors reduces reported mean regret from 1.260 to 0.688 points. Of 108 choices, 36 improve, seven worsen and 65 stay unchanged (Tables 18 and 23). Each choice concerns a five-seed recipe mean.
- **What should we retrain?** IF-Reg uses supervision, clean-logit matching, paired response matching and a margin term (p. 4). Removing the margin improves distortion from 0.257 to 0.231 yet shrinks the utility gain from 3.017 to 1.52 points (p. 7). A better proxy value can coexist with a worse decision.

## Before accepting a criticism, locate its denominator

[RUxV](https://openreview.net/forum?id=7hyFiIpcLn&noteId=IE2Giap0qs) identifies sensitivity to student-only logit scaling despite unchanged classifications (Figure 7), a corrupted earlier export, synthetic utility built from response differences and one dominant correction. The last two objections apply directly to **numerical studies**. In Appendix K (pp. 39–42), one 10.91 point correction outweighs the net benefit across 54 decisions. Equation 23 builds the response difference into the generator. This is a reason to request the same influence analysis on the neural benchmark. The 108 decisions in Table 23 have a separate denominator. The authors disclose outcome-sorted aliases in an earlier export and describe a reconstruction (pp. 29–30). The adjacent 54- and 108-cell counts need explicit mapping to the historical subset and expanded panel listed in Table 27.

[qhDZ](https://openreview.net/forum?id=7hyFiIpcLn&noteId=Jt2yqo1xaN) questions semantic validity, absent mask provenance, incomplete uncertainty and cost versus direct validation. Generated annotation channels do appear on pp. 35 and 50. Tables 9 and 26 separately report two blinded reviewers and adjudication of 13 disagreements over 2,592 benchmark selection pairs. The manuscript leaves the origin of Waterbirds masks open (p. 22). Counting arithmetic on cached logits also omits transformation approval, source labels and candidate evaluation (p. 17).

The [chair](https://openreview.net/forum?id=7hyFiIpcLn&noteId=sBrV30reDR) rejects and confirms no rebuttal. A useful follow-up would publish one traceable table of every changed neural decision, its teacher, validated input pairs, realized cost and utility, then show sensitivity to score calibration and the most influential task.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [qhDZ](https://openreview.net/forum?id=7hyFiIpcLn&noteId=Jt2yqo1xaN) | 70 | substantive | Distinguishes known generated labels from evidence of semantic validity and prices the audit against direct validation. |
| [RUxV](https://openreview.net/forum?id=7hyFiIpcLn&noteId=IE2Giap0qs) | 70 | substantive | Checks a logit-rescaling counterexample and finds synthetic utility defined using the quantity under test. Two distinct circularity risks. |
| [9y7o](https://openreview.net/forum?id=7hyFiIpcLn&noteId=YqoObEeRhX) | 50 | mixed | The transfer question matters. Most criticism concerns terms and exposition, offering little independent evidence on the metric. |

<!-- checked pages=1-59 reviews=all discussion=all -->
