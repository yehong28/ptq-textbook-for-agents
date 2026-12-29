# TRPQuant — Token Rearrangement and Channel Pruning for Quantizing Large Vision-Language Models

Coverage | Paper: pp. 1–14 of 14 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision only, no archived author replies or follow-ups

[Manuscript](https://openreview.net/pdf?id=VsQjZFCXQN#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=VsQjZFCXQN) · [Chair](https://openreview.net/forum?id=VsQjZFCXQN&noteId=ji8SgvCqSj) · [Accept](https://openreview.net/forum?id=VsQjZFCXQN&noteId=GDf7fpk7Pg)

## When a sparse token is expensive

If modality labels were sufficient to choose a quantizer, every image token could share a path. Yet Table 1 (p. 4) classifies 15.4% of LLaVA-v1.5-7B visual tokens as dense and 20.5% as intermediate. TRPQuant tries to exploit this variation in the language backbone.

Calibration first checks each token’s own top 5% of channels, then picks one fixed set per layer by maximum squared activation among concentrated tokens. Inference measures energy inside this common set. Below 75%, the full branch processes the token. At 98% or above, the sparse branch discards other channels. Between them, the token takes both branches, splitting the active part from a masked full-width residual (Eqs. 3–12, pp. 5–6). Each branch learns a FlatQuant-style transformation.

Table 2 (p. 7) gives a six-task W3A3 average of 69.9 versus FlatQuant’s 62.3 on Qwen2.5-VL-7B. Table 6 (p. 8) uses three of those tasks. Two modality-specific transforms improve 59.9 to 63.3. Activation-based routing reaches 68.0, then adding pruning gives 67.7 and lowers estimated bit-weighted operations from 0.27 to 0.18 of FP16. This suggests distinct sources of accuracy and savings.

## Three unanswered questions

[Bs71](https://openreview.net/forum?id=VsQjZFCXQN&noteId=V2VkZdV6cv) supplies a counterexample to reading Eq. 8 as a relative guarantee. Two dominant coordinates may make equal and opposite contributions. Removing a third coordinate with only half a percent of input energy then removes the entire output. The manuscript correctly bounds absolute pruning error using the discarded weight norm. Neither cancellation nor subsequent quantization error is controlled by energy alone. The reviewer also wants an exact definition of the unpruned three-group ablation, matched transform budgets and disclosure of how the thresholds were selected. The same sparse threshold governs calibration selection and runtime routing, so a sweep could change both.

[sEjx](https://openreview.net/forum?id=VsQjZFCXQN&noteId=4NQFjnkXsq) asks for QIG, SplitQ and Quant Experts, fresh domains, and the cost of rearrangement versus branch execution. Table 5’s high Jaccard overlaps show that selected channels recur when calibration size changes. The more revealing quantity is coverage of novel sparse tokens after preceding layers have already been quantized.

[cdYk](https://openreview.net/forum?id=VsQjZFCXQN&noteId=sZpUZhm7yB) requests exact projection coverage, granularity, calibration schedule and decode time. Tables 8–9 (p. 9) measure W4A16 linear kernels and W4A4 prefill. At batch one and 2,048 tokens on RTX 4090, prefill falls from 84.23 to 73.72 ms against FlatQuant while memory rises from 4.96 to 5.10 GB. W3A3 speed and single-token decode remain open.

## What acceptance leaves to test

The [chair](https://openreview.net/forum?id=VsQjZFCXQN&noteId=ji8SgvCqSj) follows the majority toward [acceptance](https://openreview.net/forum?id=VsQjZFCXQN&noteId=GDf7fpk7Pg) without resolving these technical questions. Track two failure rates separately. A token sparsely concentrated outside the fixed set may fall back to dense computation and erase savings. A token routed to pruning despite output cancellation may lose accuracy. Measuring only average task performance or channel-set overlap can hide either problem.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [sEjx](https://openreview.net/forum?id=VsQjZFCXQN&noteId=4NQFjnkXsq) | 60 | substantive | Names omitted competitors and separates rearrangement time from execution of the branches. |
| [Bs71](https://openreview.net/forum?id=VsQjZFCXQN&noteId=V2VkZdV6cv) | 70 | substantive | Constructs a cancellation example showing why small discarded energy need not preserve relative output error. |
| [cdYk](https://openreview.net/forum?id=VsQjZFCXQN&noteId=sZpUZhm7yB) | 60 | substantive | Connects precise projection coverage to the missing decode-time result alongside reporting requests. |

<!-- checked pages=1-14 reviews=all discussion=all -->
