# CAJQuant and the value of simulating a choice before committing

Coverage | Paper: pp. 1–12 of 12 in the archived text extraction, including references. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 5 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=2hbehF9EBG#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=2hbehF9EBG) · [Chair](https://openreview.net/forum?id=2hbehF9EBG&noteId=QOrOf5oylx) · [Reject](https://openreview.net/forum?id=2hbehF9EBG&noteId=tTeuhwKKjJ)

## What the authors wanted to isolate

A candidate grid changes the first rounding error. GPTQ then uses that error to move later weights, so two grids can face different inputs even inside the same group. Figure 1 and §§2–3 (pp. 2–6) separate two effects. For a given input and fixed scale, two central zero points assign the spare level to opposite tails. Earlier tail decisions can then alter the path through the group. Algorithm 1 replays that path for each candidate and minimizes accumulated compensated reconstruction loss. This is a group decision with the usual affine output format.

Table 3 (p. 8) reveals why the distinction matters. At two bits on Llama-2-70B, compensation-aware clipping with a fixed zero point yields WikiText-2 perplexity 8.300, worse than basic GPTQ at 7.990. Joint selection gets 5.150. Table 1 (p. 7) gives a 3.13 point average advantage over LeanQuant there, of which the 17.67 point MMLU difference contributes about 2.52 points by itself. Table 2 also shows C4 losses to OmniQuant on the three smaller models at two bits.

## How the reviews changed the diagnosis

* [VdiU](https://openreview.net/forum?id=2hbehF9EBG&noteId=rtJ7coYPk3) liked preserving the format but asked for a matched objective, wider search, calibration details and uncertainty. The [reply](https://openreview.net/forum?id=2hbehF9EBG&noteId=87UvCVTWCa) confirms 128 segments of 2,048 tokens and shows that with matched candidates and one zero point on 7B, the static LeanQuant objective gives 58.990 versus 28.854 for replay at two bits. The difference reverses by 0.002 at four bits, where the three-seed downstream means also differ by only 0.05 points. This controls the scoring change for one candidate set. Actual LeanQuant searches different bounds. [VdiU remained positive](https://openreview.net/forum?id=2hbehF9EBG&noteId=0Tf5lRbc2D).
* [Avt8](https://openreview.net/forum?id=2hbehF9EBG&noteId=ucAmVvtBim) weighed the uneven wins against 5 h 14 min versus GPTQ's 1 h 37 min for 70B (Table 4, p. 9). The [seed, group size and calibration checks](https://openreview.net/forum?id=2hbehF9EBG&noteId=xDn3LBiBn7) favor two bits. Narrowing the clipping range saves eight minutes on 7B yet moves two-bit perplexity from 9.645 to 16.987, with small changes at three and four bits. The [MoE question](https://openreview.net/forum?id=2hbehF9EBG&noteId=zov3ZGGc7m), [initial absence of results](https://openreview.net/forum?id=2hbehF9EBG&noteId=sjOCrBNQQ8) and [DeepSeek addition](https://openreview.net/forum?id=2hbehF9EBG&noteId=lfeCXBKp5l) show the same narrowing with bit width.
* [ZCpU](https://openreview.net/forum?id=2hbehF9EBG&noteId=Budo5pQHHV) questioned both the older architectures and the restricted zero points. The [reply](https://openreview.net/forum?id=2hbehF9EBG&noteId=Sl6Bz3vfla) adds Llama-3 and Qwen3 two-bit gains. Trying all four zero points on Llama-2-7B increases cost and reduces average accuracy. At four bits wider search can improve perplexity while lowering average accuracy.

## What survives rejection

The [chair](https://openreview.net/forum?id=2hbehF9EBG&noteId=QOrOf5oylx) credited the core effect and sought a direct NeUQI comparison and tests after outlier suppression or rotation. These are different challenges. The former asks who already solves the problem. The latter asks how much problem remains in a strong pipeline. Cross static versus replayed scoring with one versus two zero points before and after rotation, measuring tail incidence as well as quality. If only the zero-point gain disappears, compensation can still matter through errors on interior levels.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [VdiU](https://openreview.net/forum?id=2hbehF9EBG&noteId=rtJ7coYPk3) | 60 | substantive | Asks to match the objective and search space. The follow-up acknowledges the answer without identifying a decisive result. |
| [Avt8](https://openreview.net/forum?id=2hbehF9EBG&noteId=ucAmVvtBim) | 70 | substantive | Compares the actual 70B preparation times with uneven wins and follows up specifically about MoE models. |
| [ZCpU](https://openreview.net/forum?id=2hbehF9EBG&noteId=Budo5pQHHV) | 60 | substantive | Identifies the restricted zero-point set as a competing explanation. The suggested broader search is directly testable. |

<!-- checked pages=1-12 reviews=all discussion=all -->
