# A Three-Question Evaluation of Simulated Variational Quantum Feature Maps on Tabular Data

Coverage | Paper: pp. 1–54, all extracted text including references and appendices through U. Some equations and table cells are interleaved | Reviews: 3/3 | Discussion: 6/6 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · WX9SD1eUZf](https://openreview.net/pdf?id=WX9SD1eUZf) · [Reject](https://openreview.net/forum?id=WX9SD1eUZf&noteId=Pro2Lm6zfb)

## Three questions one benchmark can confuse

This is quantum machine learning, adjacent to the textbook through its evaluation design. The authors audit one simulated, usually six-qubit feature family [§§1–3, pp. 1–5](https://openreview.net/pdf?id=WX9SD1eUZf#page=1). In regression augmentation they jointly train a classical compression and circuit, concatenate three 23-output maps with raw features, then fit penalized heads. The other two experiments freeze a common training-label-informed front end, fit single maps and omit the raw block [Appendices A–B, pp. 14–15](https://openreview.net/pdf?id=WX9SD1eUZf#page=14).

1. **Does augmentation help?** In [Table 9, p. 38](https://openreview.net/pdf?id=WX9SD1eUZf#page=38) the same Lasso score of 57.85 beats the previous best of 12.20 by 45.65 points and loses to an added cubic transform at 61.37 by 3.52. With standardization on an outcome-informed 13-dataset subset, the raw comparison clears a three-part rule, requiring mean and median over two points and more wins than losses. Seven competing transforms resist it. Neither tuning the head alone nor changing scaling removes that broad distinction [Tables 10–12](https://openreview.net/pdf?id=WX9SD1eUZf#page=39). On twelve untouched datasets the raw comparison wins ten, ties one, loses one and fails its prespecified mean at −21.95. Forest Fires alone contributes −436.10 points and every mapped alternative collapses there. The prespecified clipped sensitivity passes [pp. 42–43](https://openreview.net/pdf?id=WX9SD1eUZf#page=42).
2. **Can a student copy the map?** Four of 28 pass the cached-output criteria. Charging production of training targets still leaves those four cheaper when compared to refitting the circuit. Treat circuit fitting as sunk too and none is cheaper for the observed batch [pp. 35–36](https://openreview.net/pdf?id=WX9SD1eUZf#page=35).
3. **Which wins when both learn directly?** With 13 datasets per task, seven of 56 comparisons reject after adjustment, four favoring the wide MLP over circuits. Two reuploading variants clear the mean screening hurdles against the base circuit and an inner-selected classical reference while losing to that reference on ten or eleven datasets [pp. 46–48](https://openreview.net/pdf?id=WX9SD1eUZf#page=46). Count the corrected tests separately from the screening wins.

## What the reviewers changed

- [4ZBh](https://openreview.net/forum?id=WX9SD1eUZf&noteId=dUndZbHE7x) valued the cost analyses, disliked dense prose and deferred tables and queried generality. Despite conditional encouragement over a rewrite, the [authors’ six-table reorganization and five extra screens](https://openreview.net/forum?id=WX9SD1eUZf&noteId=eJeUAxwuZS) drew [an explicit hold at 2](https://openreview.net/forum?id=WX9SD1eUZf&noteId=qFuuSSerDQ). Mostly single-seed extensions left the concern about a narrow family intact. This is a case where willingness to reread overstated the sufficiency of a writing fix.
- [vHnx](https://openreview.net/forum?id=WX9SD1eUZf&noteId=k7335Uu7Ym) especially valued the honest confirmation failure and comparator shift, but saw the outcome as predictable. [Part 1](https://openreview.net/forum?id=WX9SD1eUZf&noteId=s0GsUiihuU) distinguishes joint 100-step augmentation from 300-step controlled training, and corrects the cost interpretation. [Part 2](https://openreview.net/forum?id=WX9SD1eUZf&noteId=43PI6V3fRy) explains the paired ablation, tuned heads, clipped metric and lack of population inference. [Part 3](https://openreview.net/forum?id=WX9SD1eUZf&noteId=gr9M04bRS3) proposes reusing the control design. Removing PCA and increasing width improved 11/13 cases over the six-qubit configuration, but beat the best classical map on just 1/9 qualifying regressions. This changes two factors together and stops short of the proposed matched 12–16 qubit test.
- [GcK5](https://openreview.net/forum?id=WX9SD1eUZf&noteId=NV8R6BIgNH) found the teacher, preprocessing and overhead obscure despite extensive ablations. The [reply](https://openreview.net/forum?id=WX9SD1eUZf&noteId=NtksgMvBCM) identifies the teacher as the trained circuit and the apparent Transformer as a quantile transform. The frozen-front-end Ridge test [Table 4, p. 23](https://openreview.net/pdf?id=WX9SD1eUZf#page=23) gains 2.61 points over bypass but differs by −0.10 against a quadratic map. That small gap alone cannot establish equivalence. The original already has Figure 1 and Table 1. The underlying problem was how much raw evidence lay beyond them.

The [chair](https://openreview.net/forum?id=WX9SD1eUZf&noteId=OjlC3lTOxg) credited the rewrite but emphasized narrow scope and lack of confirmation. Keep separate the seven augmentation transforms and the six candidates for the width-23 reference [p. 44](https://openreview.net/pdf?id=WX9SD1eUZf#page=44). The responses mention a general note absent here. Revised Appendix V lies outside this manuscript.

## Transfer the stronger control

[Appendix E, pp. 21–22](https://openreview.net/pdf?id=WX9SD1eUZf#page=22) checks optimizer-entry hashes, verifies frozen groups and equalizes executed steps. Joint training gains 1.137 points, compression alone 1.027 and angles alone 0.050 before step matching. Fixing partial arms to the joint step counts leaves angles at −0.101 with interval −0.513 to +0.263. Use this pattern to separate calibration gains from a proposed quantizer update. An isolated null leaves interactions open. Also compute the best attainable adjusted p-value first. Eight independent datasets and fourteen two-sided exact sign tests make even a clean sweep insufficient at 0.05 [p. 46](https://openreview.net/pdf?id=WX9SD1eUZf#page=46).

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [4ZBh](https://openreview.net/forum?id=WX9SD1eUZf&noteId=dUndZbHE7x) | 50 | mixed | Questions generality and reconsiders the rewrite. Punctuation provides no reliable evidence about either party’s use of AI. |
| [vHnx](https://openreview.net/forum?id=WX9SD1eUZf&noteId=k7335Uu7Ym) | 70 | substantive | Compares the tiny isolated angle gain with repeat variation and asks which conclusions were already implied by the restricted configuration. |
| [GcK5](https://openreview.net/forum?id=WX9SD1eUZf&noteId=NV8R6BIgNH) | 60 | mixed | Identifies an unclear teacher and unpriced preprocessing. Several other issues concern organization of the appendix. |

<!-- checked pages=1-54 reviews=all discussion=all -->
