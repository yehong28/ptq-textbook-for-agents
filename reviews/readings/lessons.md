# Finding a lesson across all 1,008 rejections

[All lessons and reviewer estimates in one table](lessons.tsv) · [Individual reports](reviewers.md) · [How to interpret the estimates](../reviewer-evidence.md) · [The original eleven](new-ideas.md)

Choose a question first. A discussion of image compression may contain the missing control for a language model. Each paper has one editorial starting point. Counts describe where the editors put the lesson. They cannot measure how often reviewers raised that issue or how many papers were original.

| Chapter | 2024 | 2025 | 2026 | 2027 | Papers | ≥1 strict report | ≥2 strict reports |
|---|---:|---:|---:|---:|---:|---:|---:|
| [1. What is the new idea?](../taste.md) | 7 | 15 | 27 | 65 | 114 | 112 | 68 |
| [2. Which intuition should I test?](../intuition.md) | 11 | 28 | 38 | 92 | 169 | 162 | 120 |
| [3. What is the cheapest decisive control?](../kill-tests.md) | 12 | 27 | 41 | 166 | 246 | 230 | 171 |
| [4. What decision is still hard to make?](../demand.md) | 11 | 25 | 35 | 103 | 174 | 166 | 106 |
| [5. What is the contribution worth?](../contributions.md) | 10 | 15 | 30 | 109 | 164 | 159 | 111 |
| [6. Which assumption might be wrong?](../contrarian.md) | 6 | 25 | 35 | 75 | 141 | 137 | 93 |
| All | 57 | 135 | 206 | 610 | 1,008 | 966 | 669 |

A strict report is substantive, has an estimated 70% or greater chance of human-led reasoning and passes the [documented exclusions](provenance.md). These guesses are uncalibrated. Two such reports can disagree. They need not address the lesson, which can also come from an author experiment or our own check. The table preserves [the 22 newer](exclusions.md) and [20 earlier](exclusions-early.md) papers that have no strict reports.

## Read the evidence

Filter the table by chapter, year or topic. Search the lesson column for a decision such as calibration, timing or transfer. The assessments column lists the individual estimates and substance labels. Use the record path relative to this directory for the specific reasons, counterarguments and links. The manuscript field identifies known missing sections. The exceptions field points to the [additional caveats](gaps.md). Other omissions can remain.

The [language model guide](guide.md), [other catalog guide](guide-wide.md), [neighboring submissions](guide-neighbors.md), [2026 guide](guide-2026.md) and [2024–25 guide](guide-early.md) give the lessons in reading order.

## Search locally

From the textbook directory, run any of these searches. The first finds candidate controls, the second looks for two or more eligible reviewers on the same submission, and the third deliberately suppresses reviewer authority. The last two find the original eleven or a specific discussion.

```text
python -B reviews/readings/lessons.py --chapter 3 budget
python -B reviews/readings/lessons.py --year 2027 --minimum 2 --chapter 2
python -B reviews/readings/lessons.py --no-strict
python -B reviews/readings/lessons.py --shortlist
python -B reviews/readings/lessons.py --row 1029
```

Read one example that supports a rule and another where it fails. Name the observation that would decide which case you face. Check who actually made each claim before crediting a reviewer.
