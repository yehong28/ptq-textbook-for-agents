# SAWS — Forecasting Inaccurate Time Series with Sharpness-Aware Weak Supervision

Coverage | Paper: pp. 1–18 of 18 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 0 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=mabhlhpssf#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=mabhlhpssf) · [Chair](https://openreview.net/forum?id=mabhlhpssf&noteId=QkCWRH2Z5E) · [Reject](https://openreview.net/forum?id=mabhlhpssf&noteId=GvspIdBZQn)

## Suspend judgment on the reported scores

[KQ1W](https://openreview.net/forum?id=mabhlhpssf&noteId=paeflReocC) tracks a contradiction through three pages. Section 5 says the experiments have yet to run and all result cells are empty (p. 7). Table 1 contains numbers at 5% missingness (p. 8). Page 9 claims leading performance and then closes by denying any empirical outcomes. The dataset lists also diverge. Tables 1 and 2 use ETTh1 and Traffic alongside Electricity and Weather. The protocol on pages 8 and 17 names ETTm1 and ETTm2 in place of ETTh1 and Traffic. The provenance of the scores remains unresolved. No conclusion about their origin follows from those discrepancies alone.

All three reports request clarification. A [chair reminder](https://openreview.net/forum?id=mabhlhpssf&noteId=JD1411ym0J) mentions a rebuttal but neither local note archive for this forum contains an author response. The [chair rejects](https://openreview.net/forum?id=mabhlhpssf&noteId=QkCWRH2Z5E) over the discrepancy, missing ablations and the assumptions behind the weighting scheme. Page 10 discloses author use of generative AI for writing. It gives no evidence about how the table was produced.

## Can observations on one coordinate validate estimates of another?

SAWS learns a dictionary from an early prefix. A later archive stores statistics of observed histories and continuations for each code. Retrieval keys see only history. The method purges references that overlap the query before aggregating statistics. Completions fill missing inputs and generate weak targets. The forecast loss retains an unweighted component for observed labels. Its weak component divides by the number of eligible targets, so low confidence can reduce total influence (pp. 3–6, 13).

[zE7g](https://openreview.net/forum?id=mabhlhpssf&noteId=foFMwqLKXb) asks which evidence connects the sensitivity of a teacher head on observed labels to the error of historical averages on missing labels. Appendix B.2 shows that for a fixed scalar linear-head example the score grows with absolute residual. A hard valid example could therefore score highly. Proposition 4.2 needs an additional monotone relationship with weak-label error after accounting for prototype reliability. Theorem 4.3 explicitly allows a cost from selecting a different population (pp. 7, 15–17).

Hold out known coordinates from the probe and compare their completion errors across score bins within reliability strata. Compare forecasts using reliability alone, observed residuals and the proposed score at equal retained weight mass. Entirely unlabeled windows receive a neutral sharpness multiplier and need separate reporting. Success on artificial holdouts would still leave transport to genuinely missing measurements open.

## How many distinct histories supplied the evidence?

[MbRy](https://openreview.net/forum?id=mabhlhpssf&noteId=Ox2VqOeBaR) separates overlap with the query from overlap among references. Copying a reference ten times increases its cell count tenfold while preserving the same information. Equation 4 reduces estimated uncertainty in the cell mean and Equation 5 increases support credit. Appendix B.1 already explains why dependence changes the variance formula (p. 14). Compare disjoint reference windows or block-adjusted counts under long outages and biased noise, isolating input completion from target completion. An archive can obey every temporal boundary and still be overconfident.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [KQ1W](https://openreview.net/forum?id=mabhlhpssf&noteId=paeflReocC) | 60 | substantive | Traces incompatible claims through the results and conclusion and requests provenance. The report stops before technical evaluation. |
| [zE7g](https://openreview.net/forum?id=mabhlhpssf&noteId=foFMwqLKXb) | 70 | substantive | Separates the scalar residual calculation from calibration across missing coordinates and proposes two matched competitors. The assumptions remain untested. |
| [MbRy](https://openreview.net/forum?id=mabhlhpssf&noteId=Ox2VqOeBaR) | 70 | substantive | Identifies which overlap survives purging and links that dependence to the count term in Equation 4. No rerun establishes the size of the effect. |

<!-- checked pages=1-18 reviews=all discussion=all -->
