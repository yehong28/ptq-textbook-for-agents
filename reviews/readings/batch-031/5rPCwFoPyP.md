# TASKGRAPH: DYNAMIC HIERARCHICAL MEMORY FOR LONG-HORIZON LANGUAGE MODEL AGENTS
Coverage | Paper: archived extracted text pp. 1–32 of 32 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 2 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=5rPCwFoPyP) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=5rPCwFoPyP&noteId=FzeC2QWB4g)

## What kind of memory does the agent need?

Semantic retrieval can return a genuine prior observation whose value has since changed. [Sections 3.1–3.3, pp. 3–5](https://openreview.net/pdf?id=5rPCwFoPyP#page=3) ask whether tying memory to the work underway can help. TaskGraph records goals, stages, executable steps and individual constraints, evidence and variables at four levels. Hierarchical membership, execution order and dependencies serve distinct purposes. When a stage begins, an agent decomposes it using what earlier actions revealed. For the selected step it merges same-stage records, global semantic and lexical matches and active or frequently used records. An agent filters this set, writes dependencies, assembles context and writes results back after executing.

[Appendix A.3–A.5, pp. 13–15](https://openreview.net/pdf?id=5rPCwFoPyP#page=13) matters more than the word dynamic. A prerequisite can block execution. Evidence can be read without becoming such a gate. A new observation can update a variable and change what an upcoming stage will contain. The described scheduler drops steps with missing or dropped blocking prerequisites and can report scheduling failure. Redoing an already expanded stage is reserved for direct user correction. This leaves an important case open when a tool invalidates the current plan and recovery requires adding a step.

## What the experiments exercise

[Table 1, p. 6](https://openreview.net/pdf?id=5rPCwFoPyP#page=6) reports macro final-answer correctness on 291 StableToolBench queries rising from 26.66 to 41.63 with Qwen3-14B-AWQ and 46.78 to 54.96 with DeepSeek-V4-Flash over the corresponding DFS agents. [Table 12, p. 27](https://openreview.net/pdf?id=5rPCwFoPyP#page=27) narrows the attribution within the Qwen pipeline. Flat history scores 31.52, removing structured atomic records 34.27, preplanning every stage 33.74 and keeping only planning-time prerequisites 34.88. A same-backbone comparison alone leaves extra planning and extraction calls uncontrolled. AWQ identifies a backbone here. This is an agent-memory experiment, with no comparison of quantizers.

Three evaluations freeze the graph. [Table 13, p. 29](https://openreview.net/pdf?id=5rPCwFoPyP#page=29) reveals opposing effects despite shared initial atomic recall. Relative to atomic retrieval, the graph adds 67 correct static answers and 32 procedure answers but loses 25 dynamic answers, leaving 189 versus 115 overall. Both the graph and AgentRunbook-R get every procedure question right. On [LoCoMo, pp. 30–31](https://openreview.net/pdf?id=5rPCwFoPyP#page=30), recall rises from 52.06 to 73.81 against long context, precision falls from 82.24 to 61.66 and the 5,848-token mean excludes construction and retrieval. [Table 15, p. 32](https://openreview.net/pdf?id=5rPCwFoPyP#page=32) reports no significant overall MultiHop-RAG advantage and the weakest temporal score.

[Appendices C–D, pp. 17–27](https://openreview.net/pdf?id=5rPCwFoPyP#page=17) test one 320-chapter story per method with a fixed outline. Of ten planted details, two get complete traceable payoffs and six get partial advancement. The 80% progress score gives either outcome equal credit. It costs 11.28 million tokens versus 7.28 million for hierarchical summaries with three advancements. The graph costs less per advancement and more per novel. Coherence samples only chapters 50–113.

## How the reviews separated memory from planning

- [eEoL, archived score 3](https://openreview.net/forum?id=5rPCwFoPyP&noteId=w1bQgAF996) requested a worked path-revision example, staged analysis of stale-state errors, channel removals with equal candidate counts, performance by distance and the missing overflow policy for context packing. The [first follow-up](https://openreview.net/forum?id=5rPCwFoPyP&noteId=THixTE6S38) credits new channel, length, packing and repeated-generation evidence while retaining concerns over invalid plans and time-specific values. The [later follow-up](https://openreview.net/forum?id=5rPCwFoPyP&noteId=hgbZcLL2ey) credits execution traces and common-budget comparisons and says the rating will rise to 3. The archived review already shows 3, so the initial number is uncertain.
- [D1oF, 3](https://openreview.net/forum?id=5rPCwFoPyP&noteId=okog71y6Rh) found internal ablations persuasive but asked whether spending the same budget on reflection or verification would close the DFS gap. Other proposed checks include query-time state resolution, a runbook-only procedure baseline, repeated generation and disclosure of reviewer independence. [Appendix B, p. 16](https://openreview.net/pdf?id=5rPCwFoPyP#page=16) confirms three judgments of one trajectory. [Table 8, p. 24](https://openreview.net/pdf?id=5rPCwFoPyP#page=24) measures agreement on 60 method-hook pairs. Neither measures variation across independently generated trajectories.
- [4jAT, 2](https://openreview.net/forum?id=5rPCwFoPyP&noteId=NzbZ3ZpRha) wanted HiAgent or the same planner with hierarchical summaries, including identical calls, stopping rules and tool budgets. Comparing identical question groups by length would test whether the gain grows with horizon. An actual recovery trace would separate replacing invalid steps from dropping them.

The [chair](https://openreview.net/forum?id=5rPCwFoPyP&noteId=3JHzEFwYE5) reports statistically inconclusive incremental benefit over same-planner summaries and insufficient evidence for autonomous replanning. Reviewer and chair notes reference additional experiments, but the archive contains no author replies to inspect. Their numerical results cannot be reconstructed here.

## Textbook verdict

Retain the distinction between a record that is relevant, one that is currently valid and one that authorizes an action. Give two otherwise identical agents the same planner and a history containing an expressly superseded value. Test both the current value and one valid at a specified past time. Next invalidate a prerequisite during execution and score whether the agent constructs a recovery path. Report retrieval, value selection, plan revision and final success separately.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [eEoL](https://openreview.net/forum?id=5rPCwFoPyP&noteId=w1bQgAF996) | 70 | substantive | Proposed fixed-count retrieval ablations, retained two specific doubts after the first reply and updated after traces and common-budget comparisons. The referenced author messages are missing. |
| [D1oF](https://openreview.net/forum?id=5rPCwFoPyP&noteId=okog71y6Rh) | 60 | substantive | Distinguished repeated judging from repeated generation and recognized that the procedure score tied a runbook. The proposed compute control was untested in the original and no follow-up is archived. |
| [4jAT](https://openreview.net/forum?id=5rPCwFoPyP&noteId=NzbZ3ZpRha) | 60 | substantive | Identified the specific limit on re-expanding an active stage, requested a recovery trace and a same-planner summary control. No later personal assessment is visible. |

<!-- checked pages=1-32 reviews=all discussion=all -->
