# Towards Dense Capability Recovery of Ternary Quantized LLMs

Coverage | Paper: pp. 1–33 of 33 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 9 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=2j2PCoIKdi#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=2j2PCoIKdi) · [Chair](https://openreview.net/forum?id=2j2PCoIKdi&noteId=jpaTmgeo7Q) · [Reject](https://openreview.net/forum?id=2j2PCoIKdi&noteId=Bn3o526YQ3)

## What does it mean to recover a capability?

The paper asks which properties survive a long training budget after replacing most weights by three levels. Equation 6 (p. 4) chooses nonzeros above 0.6 times the group mean absolute weight, then rescales them to preserve group energy. Matching the first absolute moment is approximate. Reloading this projection preserves its values, a useful property when exporting weights repeatedly to rollout workers (§A.4, pp. 15–16). The vocabulary uses a separate ternary rule and is frozen during reinforcement learning. Continuous BF16 parameters accumulate updates while the model executes with ternary weights.

The main sequence is full-vocabulary forward-KL distillation from a same-size teacher, then math and multi-domain reinforcement learning. The authors interpret a narrowing gap between success within eight samples and one-sample accuracy as evidence of making reachable answers more reliable. Reconstruct both endpoints before accepting that interpretation. On non-thinking 8B Math-500, one-sample success rises from 76.8 to 79.5 and the gap contracts from 14.8 to 7.5 (Tables 2–3, p. 7). This implies that success within eight **falls** from about 91.6 to 87.0. Improving reliability on some questions could coexist with losing reach on others. Only paired question-level results can reveal the mix.

## Which claims survived the discussion?

- [5HEb](https://openreview.net/forum?id=2j2PCoIKdi&noteId=oXRH7NT9d5) wanted the paper centered on recovery, a reproducible account of the final stage and an independently testable checkpoint. The authors [outlined a restructuring](https://openreview.net/forum?id=2j2PCoIKdi&noteId=d40g86g3Xd) and [described 25,427 prompts](https://openreview.net/forum?id=2j2PCoIKdi&noteId=lf2E0WbIYA) but named four reward categories for a stated five components and left per-size training horizons unclear. [Internal checks](https://openreview.net/forum?id=2j2PCoIKdi&noteId=c2wLJZfPvI) include inspecting attention and output tensors. Weights were unavailable for independent evaluation during discussion. Appendix F (pp. 27–30) is unusually useful about failures. One training run raised reward from 0.147 to 0.362 while held-out accuracy fell 13 points.
- [3aD6](https://openreview.net/forum?id=2j2PCoIKdi&noteId=mAB6n5HuGu) questioned novelty, cross-family transfer, one training seed and the change from Jensen–Shannon divergence in the quantizer comparison to forward KL in the main pipeline. The [stage-order control](https://openreview.net/forum?id=2j2PCoIKdi&noteId=jP5AAlgrNX) supports starting multi-domain training from the math stage but adds training. The [endpoint explanation](https://openreview.net/forum?id=2j2PCoIKdi&noteId=QNejq5WzAC) distinguishes teacher-forced agreement from generated answers. After 400K updates, Energy-OPT achieves the lowest KL but 41.02 GSM8K against AbsMean’s 47.81 (p. 21). [The authors limited the claim](https://openreview.net/forum?id=2j2PCoIKdi&noteId=TcJO5e8LMR) to these 1.7B runs. Three decoding seeds measure a different uncertainty.
- [PRBV](https://openreview.net/forum?id=2j2PCoIKdi&noteId=QcYywI2yJb) recomputed the deployment comparison including long-form, tool and agentic tasks. [The authors confirmed](https://openreview.net/forum?id=2j2PCoIKdi&noteId=zR4xBpNo9N) that 8B ternary beats 4B Q4 on eleven tasks, 67.53 to 66.68, and loses on all nineteen averaged together, 50.99 to 52.80. They [corrected the Q4 label](https://openreview.net/forum?id=2j2PCoIKdi&noteId=tpZCGXD8gS) to importance-calibrated Q4_K_M and added another roughly two-bit alternative. [PRBV maintained the score](https://openreview.net/forum?id=2j2PCoIKdi&noteId=jasK0qSK1E) over recovery cost and missing stronger four-bit controls. The [final reply](https://openreview.net/forum?id=2j2PCoIKdi&noteId=StQnVoz2YL) separated this issue from the recovery findings.

## Verdict

The [chair](https://openreview.net/forum?id=2j2PCoIKdi&noteId=jpaTmgeo7Q) rejected on novelty, robustness and practical significance. Only one reviewer follow-up appears in this archive despite the chair mentioning two. Keep the 99.2% headline tied to its definition, the uncapped mean of eleven task-specific ratios to 8B BF16 in non-thinking mode (Eq. 8, p. 5). A buyer deciding between model sizes needs absolute scores weighted by intended use alongside measured memory and speed (pp. 8–9).

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [5HEb](https://openreview.net/forum?id=2j2PCoIKdi&noteId=oXRH7NT9d5) | 60 | substantive | Locates the underdescribed recovery stage and asks for a checkpoint to test the claimed result independently. No visible replication. |
| [3aD6](https://openreview.net/forum?id=2j2PCoIKdi&noteId=mAB6n5HuGu) | 70 | substantive | Notices the divergence objective changes between the selection experiment and main pipeline. This exposes a specific transfer assumption. |
| [PRBV](https://openreview.net/forum?id=2j2PCoIKdi&noteId=QcYywI2yJb) | 80 | substantive | Recomputes which option wins after restoring the harder tasks and revisits whether recovery is worth its training cost after author confirmation. |

<!-- checked pages=1-33 reviews=all discussion=all -->
