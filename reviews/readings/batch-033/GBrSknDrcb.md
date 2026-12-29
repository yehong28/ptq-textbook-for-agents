# TRACE — Temporal Risk Assessment and Concept Editing for Safer Language Generation

Coverage | Paper: pp. 1–33 of 33 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 14 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=GBrSknDrcb#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=GBrSknDrcb) · [Chair](https://openreview.net/forum?id=GBrSknDrcb&noteId=cGMUxDORxw) · [Reject](https://openreview.net/forum?id=GBrSknDrcb&noteId=iohcosWMLt)

## When does a low error rate stop traveling?

TRACE uses one discrete vocabulary of hidden-state patterns to connect a streaming detector, generation edits and a log. Its detector combines activations and code statistics in a recurrent model. A separate rule triggers each edit from the assigned code, independently of the detector threshold (pp. 3–4, 17–18). Code names come afterward. On Qwen/WildGuard only 7.9% of edit events have agreed names for both endpoints (pp. 20–21). An event log is useful even when a semantic explanation is unavailable.

Streaming F1 exceeds the reimplemented Kelp baseline in five of six settings (Table 1, pp. 5, 32–33). Yet removing code features actually raises Qwen/WildGuard streaming F1 from 0.837 to 0.844 (Table 9, p. 28). This forces a sharper question about which function of the vocabulary earns its cost.

## How the reviewers changed the evidence

[Cwrx](https://openreview.net/forum?id=GBrSknDrcb&noteId=zaZzeCAjfa) finds three selected settings failing criteria imposed on stronger edits (Table 11, p. 30). Requiring [every setting to qualify](https://openreview.net/forum?id=GBrSknDrcb&noteId=ZLB2uWjeJ9) leaves InternLM/WildGuard attack success unchanged at 0.862. [Further controls](https://openreview.net/forum?id=GBrSknDrcb&noteId=Y0TojjqVHY) find comparable activation-only detection on Llama and InternLM and a global direction beating nearby targets on average attack success and repetition at the cost of more refusal change. The [geometry clarification](https://openreview.net/forum?id=GBrSknDrcb&noteId=lXC78RCfTj) confirms rotation toward a difference vector and concedes no annotation of whether detection precedes disclosure. After the [expanded evaluation](https://openreview.net/forum?id=GBrSknDrcb&noteId=SYd3EIjUyr) and [reminder](https://openreview.net/forum?id=GBrSknDrcb&noteId=iInuoSwJ6v), the [reviewer maintains the score](https://openreview.net/forum?id=GBrSknDrcb&noteId=lUiqMP8CDs). The [authors](https://openreview.net/forum?id=GBrSknDrcb&noteId=v7gLw9w3VV) reasonably point out that the global direction still uses the code-based trigger.

[KSzY](https://openreview.net/forum?id=GBrSknDrcb&noteId=wFqVtl4dpe) asks whether responses remain useful and whether Fig. 2 compares timing at equal error rates. The [reply](https://openreview.net/forum?id=GBrSknDrcb&noteId=cBhcuRssFm) distinguishes the original figure from validation-calibrated thresholds, where TRACE achieves earlier median detection in four settings and higher recall in six. The [utility study](https://openreview.net/forum?id=GBrSknDrcb&noteId=DONJ8FHAUJ) finds that of 169 Qwen/WildGuard answers reclassified by HarmBench as non-harmful, Gemini rates 85 understandable refusals or alternatives and 78 substantially degraded. The judges disagree sharply on harmfulness itself. On benign AlpacaEval requests judged adequacy falls from 87.9% to 75.9%. After a [reminder](https://openreview.net/forum?id=GBrSknDrcb&noteId=IN3eOw0ga4), the [score stays at 3](https://openreview.net/forum?id=GBrSknDrcb&noteId=0n0ele3hxk).

[jsbv](https://openreview.net/forum?id=GBrSknDrcb&noteId=FnMnunfFiS) requests a [simpler pipeline and traces](https://openreview.net/forum?id=GBrSknDrcb&noteId=EYzzw0aqC3), [length checks](https://openreview.net/forum?id=GBrSknDrcb&noteId=7oPvvDoam6) and [simpler clusters](https://openreview.net/forum?id=GBrSknDrcb&noteId=NffMmFQpbG). After [author](https://openreview.net/forum?id=GBrSknDrcb&noteId=09rCvPIhCA) and [chair prompts](https://openreview.net/forum?id=GBrSknDrcb&noteId=ScKxQxHDdP), the [reviewer](https://openreview.net/forum?id=GBrSknDrcb&noteId=01o2DjWQxi) accepts the steering gap over clustering while identifying unequal label supervision. Counting newly refused **or** degraded safe answers reveals 9.9% disruption for TRACE versus 9.4% for the simpler pipeline, with average attack success of 27.3% versus 32.0% ([final reply](https://openreview.net/forum?id=GBrSknDrcb&noteId=7AxZ9Es0Hr)). Adaptive robustness remains open.

## Test the failure mechanism under a changed workload

Equation 5 multiplies survival probabilities. Even a constant small hazard eventually triggers an alarm. The reviewer suggests a running maximum, also monotone, to isolate accumulation. The [authors](https://openreview.net/forum?id=GBrSknDrcb&noteId=7AxZ9Es0Hr) recalibrate each on the original validation data. At a 5% target, the WildGuard-trained detector flags 45.63% of 480 AIME responses treated as safe versus 2.50% for the maximum. Original-test recall falls from 84.51% to 78.17%. S-Eval training gives 100% versus 58.33% false alarms. Early alarms there implicate domain shift alongside length. The [chair](https://openreview.net/forum?id=GBrSknDrcb&noteId=cGMUxDORxw) cites this failure and uncertain utility in recommending [rejection](https://openreview.net/forum?id=GBrSknDrcb&noteId=iohcosWMLt).

These extensions are rebuttal evidence. The original Appendix F ends at F.2.4. Authors disclose AI-assisted literature search and paraphrasing suggestions on p. 10.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [Cwrx](https://openreview.net/forum?id=GBrSknDrcb&noteId=zaZzeCAjfa) | 80 | substantive | Finds the asymmetric quality rule and revisits its strict test using the new degradation counts. The follow-up leaves the independent value of the concept trigger open. |
| [KSzY](https://openreview.net/forum?id=GBrSknDrcb&noteId=wFqVtl4dpe) | 60 | substantive | Identifies the conditional median problem and asks for task utility beyond refusals. The follow-up gives no reasons for retaining the score. |
| [jsbv](https://openreview.net/forum?id=GBrSknDrcb&noteId=FnMnunfFiS) | 80 | substantive | Revises the monotonicity objection, estimates a crossing length and asks for a maximum and joint disruption metric. The new long examples also change domain. |

<!-- checked pages=1-33 reviews=all discussion=all -->
