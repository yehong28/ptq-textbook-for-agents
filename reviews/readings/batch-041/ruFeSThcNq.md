# Memory Has an Interface — From Facts to Accepted Actions

Coverage | Paper: pp. 1–21 of 21 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 3 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=ruFeSThcNq#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=ruFeSThcNq) · [Chair](https://openreview.net/forum?id=ruFeSThcNq&noteId=IrOazr7flU) · [Reject](https://openreview.net/forum?id=ruFeSThcNq&noteId=AxyPdH9VqM)

## A right answer can fail before execution

The authors select short arguments from the first reference action, remove matching strings from a request and restore identical marked JSON inline or in a constructed historical tool exchange. The median payload is 43 bytes. The treatment bundles role, position, boundaries and tool metadata (pp. 3–4). On 146 tasks and three models at one seed, History gains 27 successes over Inline, 29.68% versus 23.52%. Of these, 22 net successes come from two τ strata. ToolSandbox never succeeds, including on original requests (pp. 6–7). The frozen primary gate concerned noninferiority within ten points, with the upper resampling percentile added later (pp. 12–13).

The informative observation is where the difference enters. In a separate study with quantized Qwen, 58 of 59 retail pairs propose identical first calls. **All 25 pairs with different admission outcomes propose the same action.** Accompanying text violates the native text-or-tool rule. In a separate complete run, changing the rule to admit valid mixed calls while withholding their same-turn text from the user raises database successes from 1 to 56 inline and 6 to 56 historically (Table 4, pp. 7–8). Two paired outcomes still differ. The interaction interval spans −18.64 to +1.69 points. Equal totals alone establish neither equivalence nor general mediation.

## Replicate where the effect arose

[oNnT](https://openreview.net/forum?id=ruFeSThcNq&noteId=y1S4LvCpbN) notes that original prompt records and responses are missing and that GLM contributed the largest τ gain (pp. 11–12, 20). The [prospective repeat](https://openreview.net/forum?id=ruFeSThcNq&noteId=bA0pqF3rkV) uses original BF16 weights at a new GPU placement, recording all 1,832 requests. Every one of ten native History-only retail successes starts with the same proposed action as Inline but different admission. With mixed messages admitted, success becomes 42/59 versus 45/59. The paired interaction interval again spans zero. One seed leaves reproducibility open. The separate assistant-final formatting contrast still lacks a known generation boundary.

[yYgA](https://openreview.net/forum?id=ruFeSThcNq&noteId=uwWoVudGRN) asks whether the headline survives the consistency requirements used elsewhere. The [reply](https://openreview.net/forum?id=ruFeSThcNq&noteId=0e4cCE8qiq) finds 75 versus 65 successes in 360 matched observations over 40 tasks and three seeds. The whole-task test gives p = 0.291 and model directions conflict within one seed. This is a post-hoc stress test on a subset. The proposed larger-model test on the same redacted tasks remains open.

[oMTW](https://openreview.net/forum?id=ruFeSThcNq&noteId=kigk5A1pom) questions novelty beyond formatting and asks for real memory. The [new continuation study](https://openreview.net/forum?id=ruFeSThcNq&noteId=6IRskSX1yA) uses intact requests and prior session records. The larger agent already completes 11/12 tasks without records. Both delivery modes cut agent-plus-simulator requests from 180 to 118 and exact repeated lookups from 29 to zero in a post-hoc count. Cost of recovering information exposes value hidden by near-ceiling success. Retrieval competition, updating and comparison with named systems remain untested.

The [chair](https://openreview.net/forum?id=ruFeSThcNq&noteId=IrOazr7flU) rejects the broad advantage. Separate its two limits. Changing execution and repeating across seeds address different questions on different panels. The more durable lesson is to log proposal, acceptance, execution and recovery cost separately. Page 9 discloses AI assistance throughout design, execution, interpretation and writing.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [yYgA](https://openreview.net/forum?id=ruFeSThcNq&noteId=uwWoVudGRN) | 70 | substantive | Transfers a consistency criterion across experimental panels and asks for independently sourced records. The prediction that scale alone eliminates the effect remains untested. |
| [oNnT](https://openreview.net/forum?id=ruFeSThcNq&noteId=y1S4LvCpbN) | 70 | substantive | Identifies GLM from the decomposition and requests prospective rendered tokens and admission events. The original historical prompts remain missing. |
| [oMTW](https://openreview.net/forum?id=ruFeSThcNq&noteId=kigk5A1pom) | 60 | substantive | Reinterprets equal totals through the execution framework and asks for actual memory comparisons. Equal totals alone cannot establish that all delivery effects vanish. |

<!-- checked pages=1-21 reviews=all discussion=all -->
