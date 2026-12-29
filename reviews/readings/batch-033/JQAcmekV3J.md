# Auditing Model Fusion under Asymmetric Loss

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=JQAcmekV3J#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=JQAcmekV3J) · [Chair](https://openreview.net/forum?id=JQAcmekV3J&noteId=liBYhsEtJ9) · [Reject](https://openreview.net/forum?id=JQAcmekV3J&noteId=iX91xxT0Hp)

## What question would make a weaker certificate worth using?

A four-action decision rule pays 1,000 for missing a failure and 10 for escalating a normal case (Table 3, p. 12). The authors ask whether fusion suffers when each classifier’s reliability reduces to one number. They hold the hard labels, prior, calibration counts, smoothing and likelihood-product code fixed. One arm uses each model’s fitted confusion matrix. Its competitor converts the same table’s overall accuracy into a symmetric channel (pp. 3–4).

On NSL-KDD, mean risk-weighted loss is 112.295 with symmetry and 5.935 with the full table. The actions differ on 284–316 of 500 examples per seed. On CICIDS2017 they differ on at most two (Tables 5–6, pp. 16–17). The much smaller 1.511-point NSL-KDD gap in Table 1 (p. 6) uses weighted averaging as the reference. The retrospective sample-size calculation there answers a different question.

## The reviewer’s stronger control is already observable

[35bp](https://openreview.net/forum?id=JQAcmekV3J&noteId=9PDeCMIwqj) checks Theorem 4 (pp. 7–8, 15). For fixed voting against a fixed comparator with reliabilities of one half, the certificate lower-bounds voting risk by counting only losses incurred on failure rows, setting the rest to zero. If that lower bound exceeds an upper bound on the comparator’s total risk, voting can be rejected. But the original total loss on every row is observable. Restoring omitted nonnegative losses can only raise the sample mean, and the same bounded range gives the same Hoeffding penalty. The resulting margin weakly dominates the proposed one on every sample. Variance-adaptive penalties would need a separate check.

A distinct purpose survives. Does the rare class alone suffice to condemn this rule? The answer is yes for all ten NSL-KDD seeds with the full calibration comparator and inconclusive for the other domains (Table 2, pp. 8–9). The reviewer also suggests keeping every diagonal recall while making each row’s off-diagonal errors uniform. This separates two constraints removed together in the headline test. A further concern is using interval widths from a cached replay that reproduces only eight AI4I seeds (p. 3).

[KkZE](https://openreview.net/forum?id=JQAcmekV3J&noteId=6pGfFsljG5) asks where the earlier experiment came from and challenges the novelty of machine-checking elementary arguments. Table 4 (p. 13) does give the prior results but their provenance is hard to trace. [mSQN](https://openreview.net/forum?id=JQAcmekV3J&noteId=9d49UNEz9s) challenges the choice of actions, cost values, limited domains and undefined terms. The claim of no cost sweep overlooks Appendix A (p. 12), which reports a CICIDS2017 winner change at maximum loss 8,000. The separate archive S1–S7 indexed on p. 19, including sweep details, is outside this reading.

## Report a tie separately from a reversal

Equation 4 (p. 5) checks if deleting one observation reverses the sign. If just one row contributes, deletion erases the contrast without reversing it. Five CICIDS2017 seeds have exactly that property. Report the count alongside sensitivity. No response is archived. The [chair](https://openreview.net/forum?id=JQAcmekV3J&noteId=liBYhsEtJ9) cites novelty, evaluation and readability before [rejection](https://openreview.net/forum?id=JQAcmekV3J&noteId=iX91xxT0Hp). Authors disclose extensive generative AI assistance in theory, proofs, hypotheses, experiments, code, data processing, interpretation and writing, with human review and automated checks (pp. 17–19).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [35bp](https://openreview.net/forum?id=JQAcmekV3J&noteId=9PDeCMIwqj) | 80 | substantive | Derives a samplewise stronger Hoeffding control at no additional measurement cost and specifies an intermediate channel. The variance-sensitive ordering is left open. |
| [KkZE](https://openreview.net/forum?id=JQAcmekV3J&noteId=6pGfFsljG5) | 50 | mixed | Identifies the uncertain provenance and elementary proof content but does little to test the audit’s empirical value. |
| [mSQN](https://openreview.net/forum?id=JQAcmekV3J&noteId=9d49UNEz9s) | 60 | mixed | Connects unexplained operational costs to external validity and checks several missing definitions. Overlooks the sensitivity result in Appendix A. |

<!-- checked pages=1-19 reviews=all discussion=all -->
