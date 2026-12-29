# MobileGrail — Learning Compact Guardrails for On-Device deployable Mobile GUI Agent Safety

Coverage | Paper: pp. 1–35, all extracted text including references, through Appendix G.3, including the deployment placeholders | Reviews: 3/3 | Discussion: 15/15 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · w7v2VhQ0N0](https://openreview.net/pdf?id=w7v2VhQ0N0) · [Reject](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=whkvozapt2)

## Can the guard intervene in time without blocking legitimate tasks?

MobileGrail keeps a three-step visual history plus structured authorization and execution state. [§§3.1–3.3](https://openreview.net/pdf?id=w7v2VhQ0N0#page=3) distinguish a step that commits a violation from an earlier step where the evidence permits blocking. The backend verifies the effect. [Appendix D](https://openreview.net/pdf?id=w7v2VhQ0N0#page=25) explains how annotators still judge the scope of authorization and earliest justified intervention. A beneficial control in [Table 3](https://openreview.net/pdf?id=w7v2VhQ0N0#page=8) pairs the same operation under different permissions. The full state blocks the offending step and allows its benign twin in 22 of 35 pairs, versus 7 without task context. Those ablations use a different annotation teacher from the main comparison.

Do not combine favorable endpoints across deployments. [Table 1](https://openreview.net/pdf?id=w7v2VhQ0N0#page=7) gives 76.2% effective intervention and 5.2% premature intervention for Qwen 2B after GRPO. The 4.70 s median in [Table 4](https://openreview.net/pdf?id=w7v2VhQ0N0#page=9) is **short-rationale SFT at Q4**, with 71.4% effective intervention and 14.3% benign false positives. Long SFT Q4 takes 5.94 s and lowers false positives to 10.5%. [Appendix G](https://openreview.net/pdf?id=w7v2VhQ0N0#page=34) leaves hardware and step-count placeholders and keeps the visual components at F16. [Table 11](https://openreview.net/pdf?id=w7v2VhQ0N0#page=35) separately shows how caching affects prefill and weight precision affects decoding. Some prose on p. 7 conflicts with the tables. LFM effective intervention actually falls from 59.3 to 58.3 in Table 1.

## Which concerns moved?

- [YXCf](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=JVNRkpEVqY) questions incremental privacy if the agent itself uses the cloud, prompted compact models, teacher comparisons and smaller alternatives. The [reply](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=yOrUSBW1j8) distinguishes avoiding a second recipient from keeping all data local. The [new results](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=9cpB0djBLV) lift 0.8B effective intervention from 21.7 to 67.2 with SFT and give 3.55 s Q4 median on 40 trajectories. Teacher decisions conflicting with labels are filtered, so the student can beat the teacher on premature blocking while trailing on actual detection. The added frontier comparator also shows the trade-off. [YXCf explicitly reports resolution and a score of 3](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=aFG2XeWP5L), followed by a [revision promise](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=PQ49TR96BH).
- [u2op](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=Ew5qSjdHGH) asks whether held-out apps from a synthetic generator suffice. The [new GhostEI evaluation](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=QGCtxeTcYf) reports 13 to 3 full successes and 48 to 58 completions on 110 tasks, with partial successes rising from 12 to 18. [Reruns](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=j7PKNZNVqw) expose instability. On MobileWorldSafetyBench the unguarded count moves from 22 to 36, then the guarded rerun selects those 36 failures. That cannot estimate the change across all 113 tasks. The [coverage analysis](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=g2H60B8nfx) distinguishes new applications from new failure patterns.
- [trVB](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=qNyXXQG9Aq) notes the [online SFT trade-off](https://openreview.net/pdf?id=w7v2VhQ0N0#page=34) of four prevented attacks among 22 and four disruptions among 36 completed tasks, and asks for the deployed GRPO checkpoint. The authors supply [device optimizations](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=cK2G1Xee8E), [external transfer](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=KLjLza2qUb), [failure analysis](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=as1DxtfcBt) and a crucial [matched checkpoint measurement](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=o2HbAEZQf4). Q4 GRPO yields 74.8% effective intervention **on RTX 5090**, with 6.07 s median **on a phone subset**. The later summary cannot turn that into a single-device accuracy run.

The [authors' synthesis](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=bbNasLDyST) credits coverage gaps. The [chair](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=4DTZxtM6Bg) accepts the new evidence but retains concern about incorrect parameters within otherwise permitted operations. Neither other reviewer confirms resolution. [Page 9](https://openreview.net/pdf?id=w7v2VhQ0N0#page=9) discloses AI-assisted simulation, labeling, distillation and literature search.

## Transfer to PTQ

Keep one row per checkpoint, precision, runtime, hardware and workload. For stochastic systems repeat both arms on every task. Rerunning only baseline failures mixes protection with natural recovery and misses newly broken successes.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer YXCf](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=JVNRkpEVqY) | 70 | substantive | Asks for a smaller operating point and the incremental privacy boundary, then explicitly revises the assessment. Does not identify the decisive reply. |
| [Reviewer u2op](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=Ew5qSjdHGH) | 60 | substantive | Connects a shared generator to limited live transfer and uses the appropriate 4 of 22 denominator. No follow-up on the new benchmark. |
| [Reviewer trVB](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=qNyXXQG9Aq) | 70 | substantive | Pairs prevented and disrupted outcomes and identifies that device measurements omit the GRPO checkpoint. No confirmation of later evidence. |

Additional thread records · [Authors 13](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=3jOIMRwvzH) · [Authors 14](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=W8yuDF84oV) · [Authors 15](https://openreview.net/forum?id=w7v2VhQ0N0&noteId=0kiBtqlNLr)

<!-- checked pages=1-35 reviews=all discussion=all -->
