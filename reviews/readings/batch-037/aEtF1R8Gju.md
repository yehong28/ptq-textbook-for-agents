# From Memory to Authorized Action — How State Representations Shape LLM Agent Decisions

Coverage | Paper: pp. 1–62 of 62 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=aEtF1R8Gju#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=aEtF1R8Gju) · [Chair](https://openreview.net/forum?id=aEtF1R8Gju&noteId=Dd7D8GhvPU) · [Reject](https://openreview.net/forum?id=aEtF1R8Gju&noteId=sexkKCUFe6)

## How can accuracy improve after losing every authorized action?

ReCASH-PM asks whether an agent that remembers a request can tell if it should act on this occurrence now. A writer extracts state and an executor can act, wait, verify or close the request. The primary test samples 128 dialogues with four observation cuts apiece. Half the dialogues in each source satisfy selected lexical patterns. Human judges agree initially on 412 decisions and resolve the other 100 (pp. 4–5, Table 86). A decision label says little about which fields the writer recovered correctly.

For Llama Q4, reading the history produces 77 correct executions out of 88. Compiling the Original state produces zero, deferring 80 and closing eight. False execution among the other 424 cases falls from 81.60% to 0.24%. Overall accuracy rises from 25.59% to 36.13% (Tables 1–2, pp. 5–6). Even guessing RETIRE on all 512 would yield 227/512 or 44.34%. This comparison reveals why the execution counts matter. Revised recovers 34 true actions at 35.38% false execution. It fails the joint criterion against Direct. The Q4 and Q8 checkpoint sources differ, precluding a precision attribution.

## What can a rule diagnose?

[8fqi](https://openreview.net/forum?id=aEtF1R8Gju&noteId=DneIDNFSef) asks what this audit adds to EAL-Bench interventions, StateMem controls and PIS lifecycle logic. Revised changes schema, instructions and the writer cap from 384 to 768 tokens. Even at fixed acquisition, showing just fields removes the summary and evidence quote. Llama Q4 recall and false execution both rise against summary alone (§5.2). This locates sensitivity to available information. The historical Gemma result cited by the reviewer concerns an earlier protocol. In the current panel the revised field rule excludes all 88 authorized cases while the executor still acts on 12 (§5.1). Calling all 88 extraction failures would count the executive decisions incorrectly.

[XdCn](https://openreview.net/forum?id=aEtF1R8Gju&noteId=Su5hdIhUvG) raises conservative action rates as a sufficient alternative and flags the perfect rule on supplied labels. The paper acknowledges that construction. The useful diagnostic is more specific. A guard that can only change an output to RETIRE cannot recover the 80 deferrals. A follow-up could independently label occurrence, current authorization and closure evidence, then replace one erroneous field at a time and count recovered actions alongside newly unauthorized ones.

[62sG](https://openreview.net/forum?id=aEtF1R8Gju&noteId=SVtQzbOYPx) questions the two small model families, crowded figures and execution evidence. One PM-Bench week per controller and low ToolSandbox success cannot establish deployment effects (pp. 19–20). ABCD has different native actions. Earlier supplied-event and human-panel results on pp. 52–62 also use different protocols. Pooling them would inflate independent support.

## Separate a chair report from a reproducible comparison

The [chair](https://openreview.net/forum?id=aEtF1R8Gju&noteId=Dd7D8GhvPU) cites a matched DeepSeek control where adding explicit relations changes action rates. True actions rise from 71 to 78 and false actions from 50 to 90, with 364 versus 377 correct overall. The chair also cites Table 114. The archived text ends at Table 102 and there is no archived rebuttal. These additional numbers are chair-reported only. Page 10 discloses author AI assistance from research design through analysis and writing, with human reference judgments.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [8fqi](https://openreview.net/forum?id=aEtF1R8Gju&noteId=DneIDNFSef) | 70 | substantive | Uses historical field behavior and prior interventions to question what can be localized. The historical protocol differs from the current one. |
| [XdCn](https://openreview.net/forum?id=aEtF1R8Gju&noteId=Su5hdIhUvG) | 60 | substantive | Separates conservative action rates from understanding and identifies label-bearing inputs. Does not quantify the simple constant baseline. |
| [62sG](https://openreview.net/forum?id=aEtF1R8Gju&noteId=SVtQzbOYPx) | 60 | substantive | Connects weak execution evidence to the actual dialogue and trajectory units. Gives little guidance on how to validate fields independently. |

<!-- checked pages=1-62 reviews=all discussion=all -->
