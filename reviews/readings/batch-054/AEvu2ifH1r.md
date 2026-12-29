# PTNQ — Post-Training Non-Linear Quantization

Coverage | Paper: pp. 1–11, all extracted text including references, through the bibliography. Plot interpretation follows extracted captions and surrounding text | Reviews: 3/3 | Discussion: 6/6 archived responses and comments, chair report and decision

[ICLR 2025 manuscript · AEvu2ifH1r](https://openreview.net/pdf?id=AEvu2ifH1r) · [Reject](https://openreview.net/forum?id=AEvu2ifH1r&noteId=EU4CfzcHEn)

## When a better approximation still loses the buying decision

PTNQ asks whether the fixed spacing of affine weight levels wastes bits in the tails. [Sections 2–3.1, pp. 2–5](https://openreview.net/pdf?id=AEvu2ifH1r#page=2) describe symbolic generation, filtering for inverses, domain guards, per-channel initialization and fitting, then selection by task performance. In the actual trial the authors use 19 primitives at composition depth zero, one function family per model and bitwidth, with channel-specific parameters. [Figures 4–6, pp. 6–8](https://openreview.net/pdf?id=AEvu2ifH1r#page=6) make a case for variation across models. The best four-bit function for TinyLlama trails on Phi-2. A useful engineering question follows. Can a small shortlisted family capture those differences without a full search?

[Table 3, p. 6](https://openreview.net/pdf?id=AEvu2ifH1r#page=6) reports Llama 3 four-bit perplexity of 5.833 versus 6.163 for the authors’ affine implementation, but torchao reaches 5.358. At five bits PTNQ achieves 5.181 against the floating baseline’s 5.223. The affine family participates in the search, so winning on the selection metric against that candidate is partly by construction. Identify disjoint tuning and final evaluation data, learning budgets, and uncertainty before taking better-than-baseline perplexity as generalization. [Section 3.6](https://openreview.net/pdf?id=AEvu2ifH1r#page=8) counts up to 1,140 trials per model, with about a tenth pruned across the experiment.

## Three reasons the discussion did not move a score

- [hGib](https://openreview.net/forum?id=AEvu2ifH1r&noteId=JmVYcV1Xtz) asks for nonuniform competitors, the quantizer definition, model identity and an account of heuristic complexity and cost. [Authors](https://openreview.net/forum?id=AEvu2ifH1r&noteId=lZZSkDbT2M) specify clipping and rounding, name checkpoints and acknowledge byte storage for every coefficient. Check the distinction between group size 128 in [Section 3](https://openreview.net/pdf?id=AEvu2ifH1r#page=5) and the claim of 128 functions in the response. A group can have a uniform grid even if adjacent groups have different scales. A matched learned lookup table would test the parametric restriction directly. [The reviewer](https://openreview.net/forum?id=AEvu2ifH1r&noteId=0CkDlhUdd3) acknowledges partial resolution and holds.
- [kCGD](https://openreview.net/forum?id=AEvu2ifH1r&noteId=8oZiqna3pu) argues the saved traffic must buy enough time to justify extra computation and asks for more application analysis. [Authors](https://openreview.net/forum?id=AEvu2ifH1r&noteId=2o0uptTm64) clarify that the target is linear layers and defend trading arithmetic for bandwidth. [The follow-up](https://openreview.net/forum?id=AEvu2ifH1r&noteId=6NWZrSSAI8) insists on realized benefit. The reviewer’s demand that both dimensions improve is too strong for a hard memory limit. However, a capacity case requires actually fitting the target device. On [Table 4, p. 8](https://openreview.net/pdf?id=AEvu2ifH1r#page=8), Llama 3 costs 144 ms and 13.5 GB versus affine’s 96 ms and 13.9 GB, or packed torchao four-bit at 39 ms and 5.4 GB. The implementation leaves the putative threshold crossing unobserved.
- [P4dL](https://openreview.net/forum?id=AEvu2ifH1r&noteId=GLx9rl1wjR) questions the burden of search and inference as models grow, missed baselines and the data budget. [Authors](https://openreview.net/forum?id=AEvu2ifH1r&noteId=MDI4nIiDQn) report WikiText, ImageNet and LibriSpeech, with 1,000 × 8 × 64 = 512,000 language training tokens **per layer**. Explain how those inputs enter the weight-only MSE objective described on p. 3 and whether tokens repeat. [P4dL](https://openreview.net/forum?id=AEvu2ifH1r&noteId=PxKkpzh1U0) names additional comparisons and maintains the rating. The [chair](https://openreview.net/forum?id=AEvu2ifH1r&noteId=5EXeOzMCDQ) emphasizes cost and incomplete alternatives.

## Decisive low-cost comparison

First check signed-domain round trips. An algebraic branch of an inverse for a square or cosine cannot recover both signs without a domain restriction or side information. Then freeze the winning four-bit levels. Implement both arithmetic decoding and a 16-entry per-channel lookup of the same levels with identical packing. Verify identical reconstructed weights and count metadata, temporary buffers, memory traffic and time at batch one. If lookup wins while preserving quality, keep the function search as a way to design levels and reconsider evaluating transcendental functions at inference.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer hGib](https://openreview.net/forum?id=AEvu2ifH1r&noteId=JmVYcV1Xtz) | 60 | substantive | Identifies the missing nonuniform comparator and the measured cost problem. The follow-up does not identify the remaining decisive concern. |
| [Reviewer kCGD](https://openreview.net/forum?id=AEvu2ifH1r&noteId=8oZiqna3pu) | 70 | mixed | Returns to distinguish bandwidth arguments from realized performance. A requirement to improve speed and capacity together excludes capacity-only use cases. |
| [Reviewer P4dL](https://openreview.net/forum?id=AEvu2ifH1r&noteId=GLx9rl1wjR) | 60 | substantive | Elicits tokens per layer and follows up with concrete comparators. Those methods also vary in what they quantize. |

<!-- checked pages=1-11 reviews=all discussion=all -->
