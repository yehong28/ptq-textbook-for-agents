# Research judgment from ICLR quantization reviews

**[Paper-by-paper context and corrections](../reviews/readings/coverage.md)** tracks the ongoing sweep separately from the initial screen. [What changed after reading the original 75](../reviews/readings/README.md) covers 2,029 extracted pages, all 245 reviews and 1,061 other notes on those papers.

**First check.** Ask what another researcher could do differently next week if your best benchmark result disappeared. An answer might be a failure they can detect, a constraint they can remove, a prediction about a new model or a cheap experiment that changes their decision.

The six chapters use rejected submissions and accepted comparisons. The [source index](../papers/research.md) gives current counts by decision and links each paper to its discussion and verbatim reviewer excerpts. A broader [screen of 6,862 reviews](../reviews/screen.md) helps distinguish common questions from reasons a specific submission was rejected. For a single worked example combining four reviews, start with the [sensitivity score exercise](../details/research.md).

| Start here | What to take away |
|---|---|
| [1 · Choosing a good question](../reviews/taste.md) | Separate a new problem, representation, explanation and implementation. See all 12 cases in a deliberately ambiguous sample. |
| [2 · Expert intuitions](../reviews/intuition.md) | Read the reviewer's own prediction, then check the test and the remaining uncertainty. |
| [3 · Cheap tests before scaling](../reviews/kill-tests.md) | Find the smallest experiment that could overturn your favorite explanation. |
| [4 · Recurring open questions](../reviews/demand.md) | Recognize a decision researchers repeatedly want help making. |
| [5 · What counts as a contribution?](../reviews/contributions.md) | Compare accepted and rejected papers with identical rating profiles. |
| [6 · Contrarian research](../reviews/contrarian.md) | Identify a consequential assumption, defend its strongest version and find where it breaks. |

**[What was new after the strongest objection?](../reviews/readings/new-ideas.md)** revisits all eleven rejected papers in the original “new ideas” shortlist. For each, try to make a prediction the closest existing idea could not make, then see what the reviewer and authors actually tested.

## How much weight should a review get?

[Reviewer evidence](../reviews/reviewer-evidence.md) gives two judgments for each assessed review. The **human-led estimate** is an uncertain guess about who did the reasoning. The **substance assessment** asks what the review contributes. A result you can check may remain useful when authorship is unclear. A claim about what experts believe needs independent support. The three chapters with verbatim reviewer passages include 37 in expert intuitions, 61 in cheap tests and 34 in contrarian research. Of these, 115 of 132 survive the stricter filter. A quotation count includes follow-ups and can include several reviewers on one paper. See the [review-by-review index](../reviews/readings/reviewers.md) for the basis of each judgment and coverage still pending.

[Compare the same idea across review cycles](../reviews/paired-readings.md) to see which objections return, which were addressed only in discussion, and when the new panel identifies a better control. Check [repeated passages](../reviews/readings/overlap.tsv) before inferring independent demand.

## Read across an entire group

[Search by question, year, paper or reviewer evidence](../reviews/readings/lessons.md) · [All 1,008 lessons in one table](../reviews/readings/lessons.tsv)

The five guides cover **all 1,008 regular rejections** in the four-cycle quantization inventory. Choose a research question within any guide, then follow a paper link to see what the authors tried, what each reviewer said and what the discussion settled.

| ICLR | Guide | Rejected papers | Official reviews |
|---|---|---:|---:|
| 2027 | [Catalog, LLM and PTQ](../reviews/readings/guide.md) | 181 | 569 |
| 2027 | [Rest of catalog](../reviews/readings/guide-wide.md) | 164 | 510 |
| 2027 | [Other quantization submissions](../reviews/readings/guide-neighbors.md) | 265 | 822 |
| 2026 | [Full year](../reviews/readings/guide-2026.md) | 206 | 798 |
| 2024–25 | [Both years](../reviews/readings/guide-early.md) | 192 | 767 |

The readers covered all **24,006 extracted pages, 3,466 reports and 11,709 other archived notes** for those papers. [Known gaps](../reviews/readings/gaps.md) affect 35 of the manuscripts. Read the [cross-year comparison](../reviews/readings/reviewers.md#do-this-years-reviewers-raise-less-useful-objections) before inferring a change in reviewer quality. A catalog label or rejection alone tells us little about the originality of an idea.

## Evidence

- [Disaggregated Quantization, ICLR 2027 review NhdJ](https://openreview.net/forum?id=pBIUl16cPA&noteId=EQQoPvPasx) — A new choice can be the insight. Prefill and decode have different bottlenecks, giving them a reason to use different representations.
- [Owen-MoE, ICLR 2027 review oRAr](https://openreview.net/forum?id=Hyo9CqELcu&noteId=psqTquf8qO) — Removing a component and upgrading its precision test different sensitivities.
- [Beyond Shadow Weights, ICLR 2027 follow-up aa1C](https://openreview.net/forum?id=VQXQTBmP5X&noteId=0PQLo7kBlz) — Differences in initial quantized weights can confound a comparison of training rules.
- [CurveTQ, ICLR 2027 author reply Q2](https://openreview.net/forum?id=5n4xeaG7bM&noteId=XT0A0sTEo3) — A predictor of benefit over an unweighted baseline can leave the choice between two strong methods unresolved.
- [The Super Weight, ICLR 2025 discussion](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=dDsJqGz5Ha) — A reviewer explicitly credited a mechanistic discovery independently of its immediate quantization gains.
- [When Quantization Helps, ICLR 2027 meta-review](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=cBq4DgrtdD) — Discovering that a behavior also occurs under other perturbations narrowed the quantization-specific claim while preserving an empirical finding.

[Study design and exercises](../details/research.md) · [Survey tables](../reviews/screen.md) · [Worked numerical examples](../checks/research.py) · [Paper index](../papers/research.md)

Related · [Evaluation](evaluation.md) · [Mixed precision](mixed-precision.md) · [Calibration](calibration.md) · [Reconstruction](reconstruction.md)
