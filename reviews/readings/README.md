# Reading the papers behind the reviews

[Search all lessons](lessons.md) · [Current coverage](coverage.md) · [Source gaps](gaps.md) · [All submission IDs](ledger.tsv) · [Six textbook chapters](../../core/research.md)

## What the first pass actually did

The first six chapters screened 6,862 reviews by field and cited 205 distinct OpenReview notes across 75 papers. Of those notes, 79 were official reviews, 59 were author responses, 23 were other comments, 20 were chair reports and 24 were decisions. These counts describe links. They are not a count of careful reads.

**Zero full manuscript reads were documented for that pass.** Direct, substantive passages can be identified for Beyond Full Imitation, ReplaySSM, SpinQuant and NormFix among the 75, and PatternKV outside that set. There were also title, abstract and search checks. The authors' tables quoted in rebuttals do not count as manuscript reading. The [original study design](../../details/research.md) and the new reading log describe different stages.

For the earlier shortlist, [all eleven “new ideas” revisited](new-ideas.md) covers 299 pages, 38 reports and 174 other notes. The [five guides](../../core/research.md#read-across-an-entire-group) include every regular rejection in this inventory. The shortlist and the first 75 overlap and belong to the same inventory.

## What changed after reading the original 75

The first 75 entries now have records for all **2,029 extracted pages, 245 official reviews and 1,061 other notes**. This includes 48 rejected submissions with 1,216 pages, 158 reviews and 686 other notes. The remaining 27 were accepted comparisons. The [FP4 training submission](b/OEXOAMvsc6.md) ends before its cited appendices. All eleven submitted pages are counted, but the paper stays flagged as incomplete. A separately identified preprint supplied additional evidence. These numbers cover the original citations only. The [current log](coverage.md) reports the expanding sweep. The following corrections show why the distinction matters.

| What a short excerpt missed | What to read now |
|---|---|
| A reviewer asked for a stability check the authors later supplied. The groupings varied far more than task quality. | [CAPQuant](a/0AcdxhyVou.md) |
| A favorable comparison in an author table used simulated allocation frequencies. | [Config-Owen](d/nVAjpjQ5y1.md) |
| A model sensitivity claim needed denominators separating eligible checkpoints from all checkpoints. | [One Token](d/nsIAFF5JI9.md) |
| A matched negative test existed, with extra tuning on the positive case. | [QMapAnything](d/xtMGsGokzG.md) |
| A toy calculation demonstrated a different objective from the one actually optimized. | [H-Scale](d/ypARYhkNKF.md) |
| A path that should reproduce greedy decoding did so after fixing kernel choice and arithmetic shape. | [BitNest](d/z8Y4Oua8RH.md) |

## The 345 rejections in the 2027 catalog

[Browse one transferable lesson per submission in the LLM and PTQ group](guide.md). All 181 now have records covering all 4,792 extracted pages, 569 official reviews and 1,868 other archived notes. The [companion guide](guide-wide.md) covers the other 164 rejections, 3,948 pages, 510 reviews and 1,527 other notes. Combined, that is 8,740 pages, 1,079 review documents and 3,395 other notes. Ten manuscripts cite missing manuscript sections, including separately supplied supplements, leaving 335 with no known manuscript gap. The PaceVLA chair flags one wrong-paper review. This group overlaps the initial 75. Do not add their totals. Catalog membership is an abstract label. The guide keeps neighboring cases and does not presume that every paper has a new idea.

## All 610 rejections in the 2027 inventory

[The other 265](guide-neighbors.md) add 7,007 extracted pages, 822 official reviews and 2,541 other notes. Across both groups, readers covered 15,747 pages, 1,901 reviews and 5,936 other notes. The [coverage table](coverage.md) tracks missing manuscript sections. The [reviewer assessment](../reviewer-evidence.md) distinguishes the likely origin of the reasoning from its usefulness. The [22 cases that lose all reports under a stricter test](exclusions.md) still contain evidence in the manuscripts and discussion.

## The full rejection set

The [2026 guide](guide-2026.md) adds 206 papers and the [2024–25 guide](guide-early.md) adds 192. All five guides together cover **1,008 distinct regular rejections**, including work outside language models. Each has a lesson and a separate paper record. We read all 24,006 locally extracted pages, all 3,466 official reviews and all 11,709 other available notes for these papers. The latter comprise 8,001 author responses, 1,692 comments, 1,008 chair reports and 1,008 decisions. A recorded response can repeat an experiment already described to another reviewer. For 973 the manuscript has no known missing parts. The remaining 35 have [known gaps](gaps.md). Filing a record for every case prevents a novelty judgment from silently excluding inconvenient results. It does not certify a priority claim.

## Scope and depth

All 2,020 forums in the four-cycle inventory stay on the list. The 75 already cited are first because misinterpreting them can affect a published lesson in this local textbook. All regular rejections now have readings. The remaining comparison work includes acceptances, desk decisions, withdrawals and unresolved forums. Keep the existing queue numbers. No missing document or review is a negative finding. An early version of a paper can differ from its revised rebuttal. Record which text was available.

Read the authors' own question and constraints before interpreting the criticism. Identify their closest alternative, the intervention, evaluation target and the decisive experiment. Check every official review independently, including praise. For each disagreement identify what evidence would settle it, what the authors supplied, what the reviewer acknowledged and what the chair decided. If the experiment addresses a weaker or different claim, say so. Check for corrections needed in the six chapters. Give locators for the manuscript, note-level links for the discussion and exact source credit for short quotations. Keep general lessons separate from ideas specific to the method.

**Complete** in the log requires all available manuscript pages, all official reviews and all other archived discussion notes read, with a matching paper document. When the submission refers to missing appendices, flag it in `INCOMPLETE` in the ledger script. The page tally still counts the pages actually read. A text extraction can lose plots and equations. Flag unreadable passages. When an important conclusion depends on a missing figure, seek the PDF and record remaining uncertainty. Coverage records describe human-readable analysis by the readers, not independent replication. Search hits, automated page processing and excerpts do not count toward complete pages.

## Check repeated text and repeated papers

Run `python -B reviews/readings/overlap.py` from the textbook directory. It recomputes [review text overlaps](overlap.tsv) and [cross-year title pairs](same-title.tsv). The [interpretation](../reviewer-evidence.md#when-two-reports-use-the-same-words) distinguishes shared references, form instructions, duplicated summaries and a misplaced report. Read the [paired paper comparisons](../paired-readings.md) before treating separate years as independent evidence. No matches count as full reading.

The page totals count local extractions. A reader also recovered all 32 text pages of the [ASAF supplement](batch-049/erGq3kjCmy.md), eight pages of [CLQ](batch-046/MCnbUQsSmo.md), six proof pages on [weight quantization](batch-047/PtCebqZFtC.md), 13 pages of [QuantDemoire](batch-049/ghcnO9J9PI.md), four of [SANTA](batch-044/CaOaBlq6Bv.md), five of [CondiQuant](batch-047/UVpLVGFYS2.md), eleven of [Q-Sched](batch-050/lqCvR0BDss.md), nine of [BiDRN](batch-057/bxqfyKl4lQ.md), seven of [AdCorDA](batch-059/uSiyu6CLPh.md), ten new appendix pages of [Maestro](batch-059/3mdCet7vVv.md), four of [outlier migration](batch-061/ZtlcdjE1K3.md), twenty of [Balancing Fairness](batch-061/iVaxLjVRQN.md), fourteen of [ZeroP](batch-061/lEmm0hYA2u.md) and eleven of [SqueezeLLM](batch-061/pZhdz4oyzo.md). These 154 additional pages include four repeated reference pages in SqueezeLLM. The repeated thirteen pages of the main Maestro manuscript are omitted from this sum. [Another forum](batch-091/h17M5TP0Sg.md) has a nearly identical ASAF file and reports discussing a different model. Its 15 pages count toward extracted pages read. It stays incomplete because the manuscript described by the reports is missing.

## Continue after an interruption

From the textbook directory run `python -B reviews/readings/ledger.py`. It rebuilds [coverage](coverage.md) and the [ledger](ledger.tsv) from the local archives and saved markdown. Never infer reading from the existence of a file. Run `python -B reviews/readings/ledger.py --show ID` for a paper's page count and note IDs, add `--pages 1-4` for full extracted pages, or `--kind review`, `--kind discussion` or `--kind all` for unabridged notes. `--notes ID1,ID2` selects specific notes. Inspect output for truncation and continue in smaller pieces. Read the evidence before creating a record.

Assign disjoint rows. For the original 75 the folders a, b, c, d contain rows 1–19, 20–38, 39–57, 58–75 respectively. Preserve existing assignments while readers are working. Subsequent rows have stable folder assignments in the ledger. Each reader saves a markdown record in its indicated folder with the forum ID as filename. Use a short scope statement and end with a single coverage marker, for example

```
<!-- checked pages=1-4,9 reviews=all discussion=none -->
```

Use one-based physical pages. Replace `all` or `none` with comma-separated IDs for partly read note sets. Discussion includes author replies, follow-ups, chair and decision. Update markers only after reading. Marker validation verifies that cited IDs and page ranges exist. It cannot verify the quality of a reader's attention. Never mark a missing or truncated source complete.

If a new source changes a textbook statement, correct the chapter, then run `python -B reviews/audit.py --refresh` and `python -B verify.py --numerics`. Run `python -B reviews/readings/judgment.py --refresh` after updating the citations. Then use `python -B reviews/readings/lessons.py --refresh` to join every rejection to its lesson and assessments. Recheck `python -B verify.py --numerics` after generation. The initial 75 are frozen in [the first queue](initial.txt). Keep later additions to the textbook from reordering the queue. The [reading script](ledger.py) uses the same external workspace as the [archive audit](../audit.py). Do not publish, push or share the archive.
