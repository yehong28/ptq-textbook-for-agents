# SCOUT — Token-Efficient Detection of Model Substitution in LLM APIs

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 9 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=H7MeyuziRn#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=H7MeyuziRn) · [Chair](https://openreview.net/forum?id=H7MeyuziRn&noteId=f4R6WS4y1R) · [Reject](https://openreview.net/forum?id=H7MeyuziRn&noteId=5alsjd0vSX)

## What can a cheap audit establish?

SCOUT tests whether a service answers each graded question correctly with the probability expected from a trusted reference (Eq. 1, p. 4). A replacement preserving those probabilities is invisible. A change in inference settings can shift them even with unchanged weights. Interpreting the target correctly matters for quantization, where a cheaper variant may preserve the capabilities of interest.

A mixture over candidate models predicts performance. The policy selects questions by expected evidence per estimated token, then accumulates a likelihood ratio from graded answers (pp. 5–7). Under the exact reference profile and fresh conditional responses, Proposition 1 controls the chance of ever falsely reporting a difference within one audit. Appendix C’s estimation bound can grow exponentially with the query cap. The posterior-based SAME result has no corresponding frequentist guarantee (pp. 15–16).

Table 3 (p. 8) provides a useful control. Maximizing evidence alone uses 2.7 queries and 4,000 tokens per substitution trial versus 3.0 and 1,100 under token pricing. But Appendix E (pp. 16–17) converts deterministic leaderboard observations into Bernoulli probabilities shared exactly with the audit. The simulation tests selection in favorable calibration conditions.

## The reviewers recover the experiment behind a number

[YABB](https://openreview.net/forum?id=H7MeyuziRn&noteId=N4izuk9MKi) reconciles the denominators in §5.6 and Tables 9–10 (pp. 9, 19–20) and checks the cost ratios. The [authors](https://openreview.net/forum?id=H7MeyuziRn&noteId=GUD0Jmsa1j) retract the 1,000 live count. There were 108, all correct. The 96.7% and 92.9% detection figures came from five replay seeds with an older estimator. Table 9 uses one replay run and the newer variant. The [second reply](https://openreview.net/forum?id=H7MeyuziRn&noteId=77io0grcci) changes MET’s 177× cost to 17.7×, close to the rounded 24k/1.4k, and distinguishes estimated, interval-based and newly proposed exact tests. No full new proof accompanies that table.

[TJ9L](https://openreview.net/forum?id=H7MeyuziRn&noteId=rxm5vNHH8b) asks how few-shot profiles behave on fresh calls and who pays for profiling. The [new live study](https://openreview.net/forum?id=H7MeyuziRn&noteId=t4evT32bdm) reports 10 false alarms among 700 genuine plug-in checks. Yet Table R1b explicitly marks the live comparison rates as expected and unmeasured, despite the surrounding claims. The [cost analysis](https://openreview.net/forum?id=H7MeyuziRn&noteId=wN35jjXs8f) amortizes 9.97 million tokens across 14 references. At 1,000 audits per reference that gives 1,160 tokens per check versus 9,480 if one reference bears its entire candidate pool cost.

[VsYW](https://openreview.net/forum?id=H7MeyuziRn&noteId=ARPsJOy7jN) asks for ESF and RESF, benign drift controls and unseen replacements. In the [self-hosted tests](https://openreview.net/forum?id=H7MeyuziRn&noteId=iEdvsLxAer), SCOUT flags 95.6% of GPTQ INT3 cases but only 8.9% of INT8 cases, consistent with different measured accuracy losses. Fingerprints detect nearly every weight change and require different construction access according to the authors. [Drift results](https://openreview.net/forum?id=H7MeyuziRn&noteId=ANMdlpP0nc) use different reference sets across methods and include projected entries. The [exclusion and randomization tests](https://openreview.net/forum?id=H7MeyuziRn&noteId=QM2ehXsGx0) show a real design tension. Under replay, excluding the substitute cuts same-family detection to 94%. Broadening question selection from about 13 to 186 distinct items per reference retains 99.8% in the separate randomization comparison.

## Audit the correction too

The [chair](https://openreview.net/forum?id=H7MeyuziRn&noteId=f4R6WS4y1R) credits cost accounting but cites changed configurations, concentrated selection, uncertain SAME decisions and unmeasured comparisons before [rejection](https://openreview.net/forum?id=H7MeyuziRn&noteId=5alsjd0vSX). No public reviewer update follows the [two](https://openreview.net/forum?id=H7MeyuziRn&noteId=a9zHnEfbg2) [reminders](https://openreview.net/forum?id=H7MeyuziRn&noteId=dqZZBKRhTo). Label every number by variant, live or replayed source, denominator and measured or projected status. Charge calibration over the expected useful life of the profile. Authors disclose AI assistance with language, programming and nontechnical drafting (p. 10).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [VsYW](https://openreview.net/forum?id=H7MeyuziRn&noteId=ARPsJOy7jN) | 60 | mixed | Distinguishes behavioral quality from weight integrity and names alternatives. Assumes their invariance to alignment changes and discounts the access required to create fingerprints. |
| [YABB](https://openreview.net/forum?id=H7MeyuziRn&noteId=N4izuk9MKi) | 70 | substantive | Checks the token ratio independently and traces incompatible outcomes across the live and replay tables. No public update audits the corrected evidence. |
| [TJ9L](https://openreview.net/forum?id=H7MeyuziRn&noteId=rxm5vNHH8b) | 60 | substantive | Links sparse calibration to false alarms and missing setup cost and independently catches the live audit count. No subsequent test of the amortization horizon. |

<!-- checked pages=1-20 reviews=all discussion=all -->
