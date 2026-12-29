# Auditing Dynamic Sensitivity-Selective Quantization For Low-Precision LLM Reinforcement Learning
Coverage | Paper: archived extracted text pp. 1–9 of 9 including references. Referenced separate supplement, figure images and revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=xuj4skIhiZ) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=xuj4skIhiZ&noteId=WzcwwVI7E8)

## A restart is a competing intervention

The authors ask whether a precision mask goes stale during reinforcement learning. As policy weights change, the same low-precision module can perturb a different distribution of trajectories that in turn changes future updates. [Figure 1](https://openreview.net/pdf?id=xuj4skIhiZ#page=2) finds four replacements among the ten most sensitive modules between steps zero and 100. This motivates a moving mask. It leaves open whether those changes matter at the actual budget cutoff or exceed probe noise.

[Sections 3.1–3.5](https://openreview.net/pdf?id=xuj4skIhiZ#page=3) define the intervention. Once every 20 steps, evaluate 216 single-module toggles around the previous mixed configuration on fixed teacher-forced inputs. The reference is BF16. Reverse the difference for an already protected module so that a positive benefit always favors protection. Rank by improvement in mean absolute token log-probability error per parameter. Greedily fit 503,316,480 selectable parameters, with gate projections and head separately protected. Effects are conditional on the old set, so switching many modules together can break the ranking. The monitored gap is also a different quantity, a **signed** rollout minus training log-probability averaged over tokens within each sequence, then over sequences. Opposite errors can cancel.

## Read each endpoint separately

[Sections 4.1–4.4 and Table 2](https://openreview.net/pdf?id=xuj4skIhiZ#page=5) cover Qwen3-8B Base on DAPO-17K with eight H100s. Twenty of 21 planned runs yielded scalar trajectories, with one QAT-None initialization failure. At common step 120 in inference-only low precision, Dynamic, Static and None give respective mean gaps 0.217, 3.114 and 2.871, and validation macro scores 0.413, 0.227 and 0.306. No Dynamic run had crossed the severe threshold then. Seed 33 later reached 3.30 and ended after step 140. No three-seed inference-only quality mean at 170 is justified.

With fake QAT bundled with fused-slice and MBridge changes, all observed runs stayed below the post-hoc 0.1 threshold through the display window. Dynamic had the lowest mean peak to 120, yet Static had a slightly smaller endpoint gap. At step 170 QAT-Dynamic reached 0.460 against BF16’s 0.500. [Figure 5 and §4.5](https://openreview.net/pdf?id=xuj4skIhiZ#page=7) give 410.4 seconds per logged QAT-Dynamic step versus 370.5 for QAT-None and 313.7 for BF16, excluding probes and restarts. The 37.6% saving concerns two accepted active-set reselection windows on one seed. Some protected slices are recomputed after full projection.

## Three reviews, no archived author replies

- [2fAz, 2](https://openreview.net/forum?id=xuj4skIhiZ&noteId=LylqyZFP1a) appreciated seed reporting and size-aware selection. What happens on final benchmarks against BF16 and QeRL, at what rollout time and peak memory, with what impact on exploration? [Section 5](https://openreview.net/pdf?id=xuj4skIhiZ#page=8) acknowledges that forward error can be a poor guide to gradients when reward and importance weights concentrate. The requested links remain untested.
- [msDW, 2](https://openreview.net/forum?id=xuj4skIhiZ&noteId=3vS3cxL6JU) isolated two missing controls. Static needs identical checkpoint restarts including optimizer, scheduler, RNG and data-loader handling. Then random reselection under the same protection cost tests whether turnover alone helps. The segmented unprotected baseline cannot answer either question.
- [j2db, 1](https://openreview.net/forum?id=xuj4skIhiZ&noteId=KO8RWsXHph) independently raised the restart issue and the bundled QAT changes, requested positioning against QeRL and decoding-time DP-LLM, validation task definitions, precise rounding and accumulation details, and bounds on hardware generality. The available manuscript points to a separate supplement. Its H100 Marlin W4A16 path with FP8 KV leaves native W4A4 sensitivity unverified.

The [chair](https://openreview.net/forum?id=xuj4skIhiZ&noteId=rb3W01RXwu) based rejection on attribution. In the protected pair Dynamic alone restarted. Infer-None also restarted and changed the budget.

## Textbook experiment

Branch a checkpoint into restart-only Static, random replacement matching module sizes and turnover, and the proposed ranking. Give all three the same probe workload and verify state restoration against an uninterrupted Static run. Measure one-step gradient displacement on paired rollouts and later severe-event incidence on independent runs. If random turnover closes the gap, investigate stale-mask exposure before refining the ranking.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [2fAz](https://openreview.net/forum?id=xuj4skIhiZ&noteId=LylqyZFP1a) | 60 | substantive | Requests rollout cost and final benchmarks against BF16 and QeRL. Missing appendices limit assessment. |
| [msDW](https://openreview.net/forum?id=xuj4skIhiZ&noteId=3vS3cxL6JU) | 70 | substantive | Specifies exactly which states a sham restart must preserve and proposes random reselection as a second control. |
| [j2db](https://openreview.net/forum?id=xuj4skIhiZ&noteId=KO8RWsXHph) | 70 | substantive | Separates checkpoint restart from the bundled training changes and asks for definitions of the validation tasks. |

<!-- checked pages=1-9 reviews=all discussion=all -->
