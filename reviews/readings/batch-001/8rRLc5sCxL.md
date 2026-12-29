# IUC — Intersection–Union Correction for Quantization-Activated Attacks on LLMs

Coverage | Paper: pp. 1–32 of 32 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 10 author replies, 2 reviewer follow-ups, chair report and decision. The revised tables and separate chair queries referenced in the discussion are absent

[Manuscript](https://openreview.net/pdf?id=8rRLc5sCxL#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=8rRLc5sCxL) · [Chair](https://openreview.net/forum?id=8rRLc5sCxL&noteId=f792aeAoyF) · [Reject](https://openreview.net/forum?id=8rRLc5sCxL&noteId=NQlFTUelVX)

## How a defense can win reviewer support and still be rejected

This is an appraisal of the defensive evidence. The authors want a deployer to sanitize a full-precision third-party model once and reuse it across compression formats. They combine a geometric criterion across quantizers with bounds on the size of the correction and a check on representations of clean examples (§3, pp. 4–6). One correction means one complete workflow with multiple optimization steps (Algorithm 1, p. 19). The reuse claim matters for both cost and validation. A single corrected checkpoint must support each reported configuration.

Tables 1–3 (pp. 7–8) report reductions in unwanted behavior alongside utility in several models. The authors separately apply the procedure to benign models (Table 6, p. 14). Across that benign grid, reported mean absolute changes are 0.59 percentage points on MMLU and 0.67 on MC2. This second population matters because the prospective user may have a clean model. Mean stability leaves individual changes unresolved.

## The limits of the mathematical claim

[TCag](https://openreview.net/forum?id=8rRLc5sCxL&noteId=aIPpxrZEgr) noticed that Proposition 1 bounds a worst-case displacement over hypothetical positions. The actual distance can be zero for many parameters in the default reference construction. Further, the guarantee about changing a discrete value concerns complete fixed decision intervals. The implemented references include approximations (pp. 15–18). The [authors](https://openreview.net/forum?id=8rRLc5sCxL&noteId=zlkf2mteVT) acknowledged this and reported changes in realized quantized weights. Those aggregate rates do not identify the conditional probability that an exit changes a stored value, much less behavior. The [second reply](https://openreview.net/forum?id=8rRLc5sCxL&noteId=RnGE3BKUym) added component studies, a workflow figure and broader stress evaluations. [TCag held their score](https://openreview.net/forum?id=8rRLc5sCxL&noteId=vVBCpaqHpe). The [authors](https://openreview.net/forum?id=8rRLc5sCxL&noteId=W6E9w1vzmD) promised integration.

[VDRy](https://openreview.net/forum?id=8rRLc5sCxL&noteId=X7M7HXTlos) wanted comparisons at matched utility as well as fixed parameter count. The [separate ablations](https://openreview.net/forum?id=8rRLc5sCxL&noteId=627NKynecz) explain why. Removing the union penalty improved the unwanted-event rate from 0.78% to 0.24% but dropped MMLU from 58.00 to 48.72. Its clearest role is preserving utility. The [matched-utility comparison](https://openreview.net/forum?id=8rRLc5sCxL&noteId=5GwripoPzs) still favored the proposed rule. [VDRy raised their score](https://openreview.net/forum?id=8rRLc5sCxL&noteId=vh3drgPiyt) specifically over component attribution, with [author acknowledgment](https://openreview.net/forum?id=8rRLc5sCxL&noteId=rVpZI0FCvy).

[tbj9](https://openreview.net/forum?id=8rRLc5sCxL&noteId=RioY05DKOY) pressed the gap between geometry and behavior, scale, data sensitivity, utility breadth, generic baselines and total cost. The [geometry reply](https://openreview.net/forum?id=8rRLc5sCxL&noteId=VbSyb50I5v) shows two rules changing similar fractions of stored weights with different outcomes. [Additional comparisons](https://openreview.net/forum?id=8rRLc5sCxL&noteId=xEWEnz9UBS) include noise, a larger model, another quantizer and a cost breakdown. [Extended utility tests](https://openreview.net/forum?id=8rRLc5sCxL&noteId=vX5D1TYyUv) cover coding, reasoning, instructions, long context and three calibration sources.

## Why the chair dissented

The [closing summary](https://openreview.net/forum?id=8rRLc5sCxL&noteId=K8rsnpLBUx) reports data compilation and judging corrections. The [chair](https://openreview.net/forum?id=8rRLc5sCxL&noteId=f792aeAoyF) still lacked the corrected numbers for a three-quantizer ablation that reused four-quantizer results, and details of penalty updates, constraint checks and candidate selection. Numbering matters. The chair cites Table 18. In this extraction Table 17 contains the single-versus-three comparison and Table 18 the GGUF omission test (p. 27). Several three-quantizer entries in Table 17 repeat the default results on p. 20. The archive cannot establish corrected values. For a reusable intervention, attach a run identifier and exact configuration to every row and distinguish reuse by design from reuse in error.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [TCag](https://openreview.net/forum?id=8rRLc5sCxL&noteId=aIPpxrZEgr) | 70 | substantive | Separates worst-case displacement from realizable movement in the default reference. The follow-up alone is uninformative. |
| [VDRy](https://openreview.net/forum?id=8rRLc5sCxL&noteId=X7M7HXTlos) | 70 | substantive | Asks for utility matching and explicitly reconsiders the independent effect of correction after the isolated ablations. |
| [tbj9](https://openreview.net/forum?id=8rRLc5sCxL&noteId=RioY05DKOY) | 60 | substantive | Questions the link between geometry and behavior and presses on full cost. No independent behavioral comparison visible. |

<!-- checked pages=1-32 reviews=all discussion=all -->
