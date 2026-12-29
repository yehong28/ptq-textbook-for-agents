# PepSAGE — Hierarchical All-Atom Peptide Generation with Continuous Local-Geometry States

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 3 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=YZqOG55KLK#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=YZqOG55KLK) · [Chair](https://openreview.net/forum?id=YZqOG55KLK&noteId=rz6iQOSBCE) · [Reject](https://openreview.net/forum?id=YZqOG55KLK&noteId=GPCSjcnG61)

## Two incompatible ways to read the same table

The authors want to know whether generating a continuous representation before quantization improves agreement with reference structures. The paper distinguishes the target used in training from two inputs available at reconstruction (pp. 2–5, Equations S6–S7, p. 13). This matters for attribution. A comparison between training targets need not identify which information survives in a quantized value.

The statistical unit is the target. Pages 6–7 and 14 describe removing 67 of 187 identifiers and using the same 120 for each model. Candidate measurements are summarized within target before averaging across targets. Table 1 reports lower coordinate error alongside lower diversity than several baselines. Tables 2 and 3 (pp. 8–9) change the denominator for the angular scores, from sequence-matched residues to a broader population. Table 4 shows local regularity and coordinate agreement moving in opposite directions. None of these structural comparisons establishes biological function.

## What changed during review?

[ArPV](https://openreview.net/forum?id=YZqOG55KLK&noteId=GOcF001QkI) checks the hidden input, asks whether the application claim exceeds the metrics and independently spots two inconsistencies. [The authors](https://openreview.net/forum?id=YZqOG55KLK&noteId=Kc7We1DvGB) acknowledge that the removal control left the state present upstream and that Table S6 reports a default configuration inconsistent with Equation S8 (pp. 17–18). They also replace three PepBFN entries in Table 1. The reviewer [credits the new attribution evidence](https://openreview.net/forum?id=YZqOG55KLK&noteId=WSPugxN236) while holding the rating because broader evaluation remains prospective.

The arithmetic still fails a second check. For identical paired targets with equal weights, the mean paired difference must equal the difference of means. The corrected side-chain figures give 6.900 − 9.510 = −2.610, agreeing with Table S5 (p. 16). But the other two corrected differences are 3.360 − 6.319 = −2.959 and 6.060 − 8.683 = −2.623. Table S5 reports −1.96 and −1.62. These discrepancies exceed rounding. The archived exchange does not reconcile them.

[7nP6](https://openreview.net/forum?id=YZqOG55KLK&noteId=M4ymVt8MxK) separates reconstruction fidelity from generation accuracy and asks about sampling costs and performance at common diversity. [The response](https://openreview.net/forum?id=YZqOG55KLK&noteId=IlngulvFvl) gives additional reconstruction and input controls. The small quantization error on known structures answers a narrower question than generalization. A matched comparison across methods and timing measurements remain promises. The reviewer [raises the score to 3](https://openreview.net/forum?id=YZqOG55KLK&noteId=IGM5Vl9P31).

[cAcj](https://openreview.net/forum?id=YZqOG55KLK&noteId=DN2YTipCoa) questions equal budgets across multistage competitors, training data provenance, missing broader baselines, coverage of matched atoms, sequence recovery and reliance on the headline model despite Table S2’s mixed ranking. [The authors’ audit](https://openreview.net/forum?id=YZqOG55KLK&noteId=bMRUxQqoAJ) reports 16 targets with pocket sequences identical to training examples despite zero exact identifier overlap. The response also calls the original 187 a validation pool, leaving the role of those cases in model selection unclear. The audit does not quantify the effect on ranking.

## What survives

The [chair](https://openreview.net/forum?id=YZqOG55KLK&noteId=rz6iQOSBCE) acknowledges the upward revision but finds the evidence incomplete. For a general representation study, document the population behind each statistic, which paths remain available after an ablation, and whether a correction restores all arithmetic identities. A confidence interval can be internally precise even when its point estimate belongs to a different table.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [ArPV](https://openreview.net/forum?id=YZqOG55KLK&noteId=GOcF001QkI) | 80 | substantive | Finds two independent cross-document inconsistencies and reweighs the response according to evidence delivered. The follow-up misses remaining paired-difference discrepancies. |
| [7nP6](https://openreview.net/forum?id=YZqOG55KLK&noteId=M4ymVt8MxK) | 60 | substantive | Uses the appendix diversity curve to question the default ranking and separates reconstruction from generation. The score change leaves the decisive evidence unspecified. |
| [cAcj](https://openreview.net/forum?id=YZqOG55KLK&noteId=DN2YTipCoa) | 70 | substantive | Connects identifier overlap, denominator changes and multistage training budgets to specific limitations. The magnitude of any resulting performance bias remains uncertain. |

<!-- checked pages=1-20 reviews=all discussion=all -->
