# Evolutionary-Potential-Aware Iterative Preference Learning for LLM-Based Automatic Heuristic Design

Coverage | Paper: pp. 1–12, all extracted text including references. The text ends on p. 12 without referenced Appendices A, C, D, F and G. Separately, the chair describes unarchived rebuttal material | Reviews: 3/3 | Discussion: 1/1 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · 3H1szWq0K8](https://openreview.net/pdf?id=3H1szWq0K8) · [Reject](https://openreview.net/forum?id=3H1szWq0K8&noteId=55XfoHbR3s)

## When can retrospective labels predict the next improvement?

The generator writes heuristic functions for ant colony optimization and guided local search. A mediocre program may be a useful starting point for edits. [Sections 3.2–3.5, pp. 4–6](https://openreview.net/pdf?id=3H1szWq0K8#page=4) turn that intuition into two kinds of preference. Rank four candidates sampled under the same operator and prompt, then pair adjacent strict winners and losers. Also rerank comparable ancestors after observing new descendants. Only a strict reversal for a pair produces a new search-feedback label. The distinction matters. A program moving from third to second conveys no new comparison against first place. [Section 3.6](https://openreview.net/pdf?id=3H1szWq0K8#page=6) updates LoRA adapters by direct preference optimization (DPO) when new pairs exist. The tree persists even as the generator changes.

In [Eqs. 11–14](https://openreview.net/pdf?id=3H1szWq0K8#page=5), the Evolutionary Potential Score (EPS) counts eligible descendants even if pruned, takes the best at each depth under the chosen coefficient of one, and averages those best values with depth discount 0.8. No eligible children means fallback to current fitness. The selection statistic Q instead backs up the maximum utility across retained child branches [Eq. 5](https://openreview.net/pdf?id=3H1szWq0K8#page=3). A procedural difference exists. Its marginal information and decision value need measurement.

## Three competing explanations

[JyRH](https://openreview.net/forum?id=3H1szWq0K8&noteId=SOrwDrGmTx) questioned novelty over MCTS-AHD and fine-tuning, transfer from a single Qwen backbone with task-specific settings, and whether all discarded candidates cost evaluations. [Section 4.1](https://openreview.net/pdf?id=3H1szWq0K8#page=7) and [p. 8](https://openreview.net/pdf?id=3H1szWq0K8#page=8) state a budget of 1,000 evaluations and selection before test access. They lack a transaction log showing treatment of duplicates, timeouts and failures. The important question is predictive validity. A successful search using EPS labels can coexist with EPS having little predictive power beyond current fitness, visits and Q.

[fMkp](https://openreview.net/forum?id=3H1szWq0K8&noteId=HKairCxfb2) liked controlling sibling prompts and the local model results, but asked for defaults on unseen domains, delayed updates, larger or higher-precision models, policy stability and the DPO reference schedule. [Section 2.2](https://openreview.net/pdf?id=3H1szWq0K8#page=3) defines a fixed base reference. Iterative implementation details are less clear. [Figure 3](https://openreview.net/pdf?id=3H1szWq0K8#page=9) shows that 26.6% of **completion** pairs choose a worse current objective. This is a separate fallback that imports elite responses when local comparisons fail. Its context and label reliability differ from strict sibling pairs. Split it out and measure valid executable output over updates before inferring forgetting or a diversity benefit.

[piWL](https://openreview.net/forum?id=3H1szWq0K8&noteId=gZU46kWoh6) identified the closest internal competitor, Q, and the opportunity cost. [Table 4, p. 9](https://openreview.net/pdf?id=3H1szWq0K8#page=9) reports five-run OP gaps of 2.277% without DPO versus 1.634% for original search alone. Removing search-feedback pairs costs 0.695% with a run-level SD of 0.833 percentage points. That SD alone cannot test a paired difference. Main [Tables 1](https://openreview.net/pdf?id=3H1szWq0K8#page=6) and [3](https://openreview.net/pdf?id=3H1szWq0K8#page=7) report three-run point means, with ten of twelve LLM-based wins claimed across scales. CALM takes 1.44 hours versus 3.18 here. EvoTune was also rescheduled for this shorter search. Questions about small DPO batches, uncertainty and equal elapsed time survive.

The [chair comment](https://openreview.net/forum?id=3H1szWq0K8&noteId=24cnRXQr9U) and [report](https://openreview.net/forum?id=3H1szWq0K8&noteId=HiiSOVY38Q) acknowledge author responses, including modest runtime-matched gains and EPS agreement with descendants. No author replies are archived to audit those claims. The chair still doubted novelty, statistical support and forward prediction. The [AI disclosure](https://openreview.net/pdf?id=3H1szWq0K8#page=10) covers the experimental generator, design feedback and editing.

## A test for adaptive PTQ searches

Freeze a search prefix. Choose pairs matched on immediate loss, visits and current best descendant. Allocate each side equal fresh proposals under a frozen generator and score the new best improvement on held-out data. Compare EPS and Q against this **future** outcome, stratifying by prior opportunities. Then replace EPS reversals with Q reversals or shuffled labels at equal pair count and update time in live searches. The first experiment tests prediction. The second tests whether that prediction buys better decisions.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer JyRH](https://openreview.net/forum?id=3H1szWq0K8&noteId=SOrwDrGmTx) | 60 | substantive | Separates predictive validity from gains after ablation and asks how discarded proposals count. Does not design the temporal holdout. |
| [Reviewer fMkp](https://openreview.net/forum?id=3H1szWq0K8&noteId=HKairCxfb2) | 60 | substantive | Distinguishes inverted completion pairs and suggests event-triggered updates. The fixed reference is already defined in the preliminaries. |
| [Reviewer piWL](https://openreview.net/forum?id=3H1szWq0K8&noteId=gZU46kWoh6) | 70 | substantive | Cross-checks Q against the implemented EPS coefficient and compares the ablation to original search. The direct effect of compute remains unmeasured. |

<!-- checked pages=1-12 reviews=all discussion=all -->
