# PromptQ and the difference between vulnerability and recoverability

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and supplementary material. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 4 archived nonreview notes including 1 reviewer follow-up, 1 author reply, chair and decision. Earlier author replies referenced in the thread are absent

[Manuscript](https://openreview.net/pdf?id=28zRRzqKQA#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=28zRRzqKQA) · [Chair](https://openreview.net/forum?id=28zRRzqKQA&noteId=XgpjXwnnCB) · [Reject](https://openreview.net/forum?id=28zRRzqKQA&noteId=uo0DsoUmVk)

## What is being allocated?

The authors want useful calibration pairs without real images. In §§2.2–2.3, pp. 4–6, they first quantize one module at a time, score behavioral and internal discrepancies on synthetic pilots, sample capabilities using a temperature-controlled distribution mixed with a prior, then favor images that expose representation error in the chosen module while meeting semantic constraints. Algorithm 1 on p. 19 fixes the pilot choices before image synthesis. The bit widths in Table 1 apply to the visual path. The language backbone has eight-bit weights (§4.1).

An important distinction is visible in the equations. The finite-budget term in Theorem 3.1 on p. 6 weights each inverse square-root sample count by deployment frequency and an error bound. The softmax in equations 30–36 on pp. 16–17 solves a different optimization, trading pilot sensitivity against entropy. Even a perfectly measured sensitivity can describe an error that no extra calibration will repair. On p. 18, raising the upper bound in equation 45 cannot establish that the underlying discrepancy rises.

## What the reviewers established

- [UuUJ](https://openreview.net/forum?id=28zRRzqKQA&noteId=ZuFlgouoq0) valued the consistent synthetic comparisons and allocation ablations. They requested pilot and loss details, seed variability, poorly covered capabilities, pilot costs, extreme precision and justification for the bound. Their [follow-up](https://openreview.net/forum?id=28zRRzqKQA&noteId=3hZHDjl428) acknowledged specification and variance evidence, but kept a weak rejection over modest margins, low-bit failures and the remaining theoretical gap. The [authors’ final note](https://openreview.net/forum?id=28zRRzqKQA&noteId=mC3dqU0dHy) reports five-run retention gains over generic prompts of 0.44, 0.90 and 0.54 points across three formats. They defend a design motivated by the decomposition and restrict the empirical case to the less aggressive range.
- [SmTg](https://openreview.net/forum?id=28zRRzqKQA&noteId=DiJnlQdL87) found the targeting persuasive but questioned cost, uncertainty and contradictory averages. Table 5 on p. 22 gives 7.65 hours at 128 samples against 6.93 for Generic Prompt. The 32-sample run took 2.23 hours. The budget comparison uses seven raw benchmark scores, distinct from the retention metric. The [chair](https://openreview.net/forum?id=28zRRzqKQA&noteId=XgpjXwnnCB) credits additional timing evidence. A matched-time response curve with pilot generation charged to each arm would still be useful.
- [VpHg](https://openreview.net/forum?id=28zRRzqKQA&noteId=DQlSVcQaXL) asked how module targets and bit widths enter actual prompts, how settings were chosen without validation, why the allocation differed from the heatmap, how synthetic images arose and whether the real calibration baseline was weak. Appendix A.3.2 specifies random pixels for the pilot. The Figure 6 caption on p. 23 distinguishes weighted aggregation and prior mixing from simply averaging the displayed cells. The other reviewer reports that the authors supplied details. The underlying replies are absent from this extract, so the heatmap calculation and real-data comparator cannot be independently checked here.

## What transfers

The apparent average mismatch is auditable. Recomputing Qwen2.5-VL-3B W5A5 as the mean of the nine ratios to full precision on p. 8 gives 90.761%. Omitting VQAv2 as in Table 2 on p. 9 gives 90.971%. These are the same shared task scores. Require identical task sets before interpreting a gain as an effect of prompt design. For the deeper claim, compare baseline damage with the improvement obtained from one additional batch for that capability at equal cost. Those two rankings could disagree even on the same pilot.

## What the supplement changes

The proof (§A.2.1, pp. 15–16) conditions on a frozen pilot and synthesis procedure, a fixed finite quantizer class and independent samples within each capability. Its distribution gap is a supremum over that class. A synthetic example that produces a big discrepancy for one candidate can increase coverage of failure cases or overweight rare ones. To tell which, report a held-out capability distribution separately from the one used for allocation.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [UuUJ](https://openreview.net/forum?id=28zRRzqKQA&noteId=ZuFlgouoq0) | 70 | substantive | Weighs remaining margins and the heuristic explanation after asking how capability gaps and pilot costs enter allocation. |
| [SmTg](https://openreview.net/forum?id=28zRRzqKQA&noteId=DiJnlQdL87) | 60 | substantive | Questions inconsistent averages and accounts for pilot cost in the matched comparison. No later judgment is visible. |
| [VpHg](https://openreview.net/forum?id=28zRRzqKQA&noteId=DQlSVcQaXL) | 70 | substantive | Checks how the heatmap translates into actual prompts and where bit widths enter. Part of the reply is missing. |

<!-- checked pages=1-23 reviews=all discussion=all -->
