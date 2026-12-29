# THE LOW-BIT MEMORY LAW: PRECISION BUYS PROPAGATION, DIMENSION BUYS RETRIEVAL, AND GATING MUST BE STABLE
Coverage | Paper: archived extracted text pp. 1–23 of 23 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=vTzM83OUJn) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=vTzM83OUJn&noteId=d8KkHCSJc4)

## Which memory task is actually being measured?

This submission tries to explain when a recurrent state can tolerate reduced precision at every write. [Sections 2–3, pp. 2–4](https://openreview.net/pdf?id=vTzM83OUJn#page=2) distinguish propagation of a decaying trace from retrieval against interfering writes. For scalar linear decay α with independent zero-mean inputs, stationary white additive rounding noise and no clipping, write-back error variance tends to σq²/(1−α²). Optimizing the detectable lag over decay yields an asymptotic reach scaling like 2ᵇ under adaptive calibration, with a different exponent under fixed range. Retrieval depends also on dimension and load. [Appendix A.17–18, pp. 20–21](https://openreview.net/pdf?id=vTzM83OUJn#page=20) demonstrates the importance of recalibrating as width changes. At width 256 and six bits the simulated retrieval SNR is 59.5 with adaptation versus 19.0 reusing the range.

For independent varying gates, [Appendix A.5, p. 11](https://openreview.net/pdf?id=vTzM83OUJn#page=11) proposes replacing the squared geometric-mean decay in DAMP's persistence score with the second moment E[a²]. Rare resets can drive mean log decay sharply down while barely moving that moment. Jensen orders the two proposed statistics. It does not establish which measures task impact. The gate-logit cost in Eq. 6 is proportional to **variance**, approximately 0.721σg² equivalent bits in the large-logit approximation. The abstract's linear-sounding wording fails away from σg = 1.

## Reviewers separate the valid calculation from the deployment claim

- [tVi9, score 1](https://openreview.net/forum?id=vTzM83OUJn&noteId=HNWc9oDPpe) liked the propagation/retrieval distinction but found the derivations, assumptions, calibration constant and architecture mapping too compressed. They questioned the saturation and gate-noise claims, could not locate the promised code and requested a practical regime check. [Appendix A.9, p. 14](https://openreview.net/pdf?id=vTzM83OUJn#page=14) explicitly concedes the original reach formula alone cannot explain saturation. At six bits and lag 60 the measured error keeps improving past predicted α = 0.95 to 0.995. The table gives log10 MSE −1.15 at 0.995, about 0.071, whereas the prose gives 0.063. The direction is clear. A fixed-α task ceiling and an asymptotic optimum over α answer different questions.
- [cZSD, score 1](https://openreview.net/forum?id=vTzM83OUJn&noteId=UR52EZ14he) credits the paired retrieval draws, overwrite control and five-model probe but identifies the mathematical hinge. In eₜ = aₜeₜ₋₁ + εₜ, the second moment depends on E[aₜ²eₜ₋₁²]. The proposed accumulation factor requires factorization and a vanishing cross term with εₜ. Input-dependent gates and deterministic rounding warrant direct checks of both. The reviewer also requested matched-storage, repeated-mask comparisons on pretrained GDN/KDA tasks and uncertainty for the capacity exponent. [Table 5, p. 15](https://openreview.net/pdf?id=vTzM83OUJn#page=15) resolves only three β crossings at one width, allowing competing exponents. The reviewer's belief that scripts were released differs from tVi9's report. The archive here establishes neither availability nor successful reproduction.
- [gsmV, score 2](https://openreview.net/forum?id=vTzM83OUJn&noteId=PSs7mt5l1T) accepted the conditional formulas while emphasizing the failed turnover, the shortfall at high retrieval load and presentation problems including the cut-off Table 6. [Table 13, p. 20](https://openreview.net/pdf?id=vTzM83OUJn#page=20) makes the numerical point accessible. At key width 64 and 128 entries, four-bit SNR is 1.03 versus 1.48 in FP32. An ideal interference crossover cannot guarantee near-equivalence at every load. The reviewer requests a prospective prediction on actual checkpoints.

[The chair](https://openreview.net/forum?id=vTzM83OUJn&noteId=0W1C76cwLv) focuses on dependence and weak real-model separation. No author reply is archived.

## Correct the scale of the result

[Table 7](https://openreview.net/pdf?id=vTzM83OUJn#page=16) reports a 99.7% reduction in excess Top-8 proxy risk on trained 32-channel CLEAR probes. [Tables 9–12](https://openreview.net/pdf?id=vTzM83OUJn#page=18) show a different outcome on Mamba-1 130M with distribution-shifted Chinese text. INT4 raises perplexity from 26.00 to 29.00. Protecting 192 channels gives 27.678 with DAMP versus 27.484 corrected. Mask overlap is 98.6%. The best of six random masks scores 27.502, between the two, despite the text saying it beats both. Random-mask dispersion is a baseline for selection value, not a confidence interval for a paired difference between fixed masks.

The strongest transferable test is [Table 3, p. 13](https://openreview.net/pdf?id=vTzM83OUJn#page=13). After a weak second write, two-bit MSE is 0.016 for the old value and 0.333 for the new one, the no-information level. Evaluate overwrite alongside retention, and record frozen-write fraction, clipping, gate/error covariance and per-channel downstream ablations before ranking protections. A state that remembers perfectly may have stopped accepting updates.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [tVi9](https://openreview.net/forum?id=vTzM83OUJn&noteId=HNWc9oDPpe) | 50 | mixed | Identifies assumptions that need explanation but emphasizes presentation and forecloses a score-changing test. |
| [cZSD](https://openreview.net/forum?id=vTzM83OUJn&noteId=UR52EZ14he) | 70 | substantive | Checks the independence needed for the second-moment recursion against state-dependent gates. |
| [gsmV](https://openreview.net/forum?id=vTzM83OUJn&noteId=PSs7mt5l1T) | 60 | substantive | Identifies a missing predicted turnover and a retrieval shortfall alongside layout problems. |

<!-- checked pages=1-23 reviews=all discussion=all -->
