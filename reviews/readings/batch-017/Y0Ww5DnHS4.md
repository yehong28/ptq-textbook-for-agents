# Fewer Bits, More Tokens — Rethinking KV Cache Quantization in Agentic Coding

Coverage | Paper: pp. 1–33 of 33 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 8 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=Y0Ww5DnHS4#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=Y0Ww5DnHS4) · [Chair](https://openreview.net/forum?id=Y0Ww5DnHS4&noteId=NrDNfCvhkM) · [Accept](https://openreview.net/forum?id=Y0Ww5DnHS4&noteId=dzk5jKlIFw)

## Can compressing the cache make the agent use more of it?

A coding agent’s choices change how much history must be retained. Under uniform 3-bit TurboQuant, Qwen3-Coder-30B on SWE-bench Verified takes 63.88 turns per case versus BF16’s 49.38. Increases in tool misuse, repeated loops and insufficient debugging dominate a 13-category audit (Figs. 1–3, pp. 2–4). Two auditors correlate at 0.92 on changes across ten nonzero categories. This measures agreement on aggregate changes, leaving individual labels open to disagreement (pp. 17–19).

TQ-Mix replays fixed traces at failure onset and immediately after the failure, observing 24 query tokens per window. It quantizes one head’s cache at a time, ranks layers by attention KL and checks projected output direction. One extreme layer gets BF16, four others get 4 bits and the rest stay at 3 (pp. 5–7, 20–23). The fixed-sequence error bounds allow value distortion and subsequent amplification, neither captured fully by the ranking score (pp. 24–26). Table 1 on p. 7 reports an apparent reversal. At 3.35 nominal bits, mean cache use falls from 1.56 to 1.38 GB and repository tests mark 41.6% of tasks resolved versus 38.8% at 3 bits.

## Three ways to challenge that reversal

[cgYs](https://openreview.net/forum?id=Y0Ww5DnHS4&noteId=hzeIPiU6M7) spots a confound. Both the score and the token windows change against adapted baselines. With [KL fixed](https://openreview.net/forum?id=Y0Ww5DnHS4&noteId=lLnWm1Rctl), random windows before, within or after failure miss layer 3 and yield 39.2%, 40.4% and 39.6%. Table 4b on p. 9 reports head sparsity across quantizers, insufficient to establish the reviewer's conjecture that all quantizers identify layer 3. Three greedy runs give gains of 1.4–1.8 points over CoopQ. Their normal intervals use only three run means, offering limited evidence of equivalence with BF16.

The [second reply](https://openreview.net/forum?id=Y0Ww5DnHS4&noteId=ZARzJyTIAv) defines memory as the mean of per-case peaks. TQ-Mix reduces generated tokens from 15.83k to 13.20k and turns to 51.28. Uniform 4-bit uses 2.02 GB and solves 40.8%. The authors also report manual inspection of twenty traces and clarify the separate Llama-3-8B allocation at 3.50 bits.

[BLXy](https://openreview.net/forum?id=Y0Ww5DnHS4&noteId=oxwb2RuabU) asks for unseen tasks and a single-token diagnosis. The [held-out comparison](https://openreview.net/forum?id=Y0Ww5DnHS4&noteId=nFsMortWHP) reports 41.8% versus 38.9% and 1.36 versus 1.58 GB after calibration on 50 Verified cases. Appendix C already specifies disjoint calibration, yet the reply calls the original result full-benchmark. Keep these comparisons separate. A single token retains only layer 3 of the original five. [Both diagnostics](https://openreview.net/forum?id=Y0Ww5DnHS4&noteId=mCP4WPcX1b) favor that layer, with local attention defined below 64 tokens and distant attention beyond 256. [BLXy retains the score](https://openreview.net/forum?id=Y0Ww5DnHS4&noteId=UG0c8mVV6R).

[gXMB](https://openreview.net/forum?id=Y0Ww5DnHS4&noteId=BQkkLOq2U2) asks about modern architectures, agent-specific compression and rubric validity. The [authors](https://openreview.net/forum?id=Y0Ww5DnHS4&noteId=aw7bivJJnN) compare TriAxialKV and AgentKV at different default budgets and identify two sensitive full-attention layers on a hybrid model. Transfer to further architectures remains prospective. The [rubric response](https://openreview.net/forum?id=Y0Ww5DnHS4&noteId=GeHyWEETDn) traces definitions to prior work. [gXMB](https://openreview.net/forum?id=Y0Ww5DnHS4&noteId=DfWU0P5jO2) considers most concerns addressed.

## What to retain

The [chair](https://openreview.net/forum?id=Y0Ww5DnHS4&noteId=NrDNfCvhkM) credits the repeated evaluations in recommending [acceptance](https://openreview.net/forum?id=Y0Ww5DnHS4&noteId=dzk5jKlIFw). When a cheaper operation changes how often it runs, measure both quantities and their joint cost per task. Average peak demand still leaves high-percentile capacity and time spent holding memory unresolved.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [gXMB](https://openreview.net/forum?id=Y0Ww5DnHS4&noteId=BQkkLOq2U2) | 60 | substantive | Seeks task-specific comparators and scrutiny of the scoring rubric. Little follow-up on budget parity. |
| [BLXy](https://openreview.net/forum?id=Y0Ww5DnHS4&noteId=oxwb2RuabU) | 60 | mixed | Asks for useful held-out testing while some detail of the token diagnosis is already in the appendix. |
| [cgYs](https://openreview.net/forum?id=Y0Ww5DnHS4&noteId=hzeIPiU6M7) | 70 | substantive | Spots the simultaneous change in score and token windows and specifies a control for isolating selection. |

<!-- checked pages=1-33 reviews=all discussion=all -->
