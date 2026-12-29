# OScaR — The Occam's Razor for Extreme KV Cache Quantization in LLMs and Beyond

Coverage | Paper: pp. 1–46 of 46 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 4 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=UkH0vfqnDF#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=UkH0vfqnDF) · [Chair](https://openreview.net/forum?id=UkH0vfqnDF&noteId=eDOwEmYl4l) · [Reject](https://openreview.net/forum?id=UkH0vfqnDF&noteId=0gCkwVqlPe)

## When the ablation changes the contribution

OScaR asks what goes wrong when many tokens share a two-bit range for each key channel. A token with unusually small or large norm can widen that range. Scaling all tokens to unit norm creates another problem. A small vector with uniformly small entries may become the largest contributor in channels where its neighbors are weak (pp. 4–7, 23–24). The authors apply a Hadamard rotation to spread channel energy, normalize each key token across heads, store its norm, and restore the magnitude in attention. Queries undergo the matching rotation. Values use an offline basis change and per-token quantization (pp. 27–28, 36).

The evidence for combining these steps looks strong on WorldSense. On Qwen2.5-Omni-7B with groups of 128, scaling alone lowers accuracy from 39.62 to 35.22. After rotation it improves 41.51 to 42.77 (Table 12, p. 33). Does the same interaction explain the main results?

## The experiment that changed the decision

[oJor](https://openreview.net/forum?id=UkH0vfqnDF&noteId=EqthCFONc5) notices different models, group sizes and tasks between Tables 1 and 12. The [authors rerun all eight LongBench-E tasks](https://openreview.net/forum?id=UkH0vfqnDF&noteId=hi33Jin7zy) on Qwen3-8B at group size 32 with a 128-token residual buffer, fixing value processing. Plain INT2 scores 47.66, rotation 48.33, scaling 47.84 and both 48.45. Scaling gains 0.18 alone and 0.12 after rotation. The interaction estimate therefore changes from +5.66 on WorldSense to −0.06 here. This separate run must use its own full-method score, distinct from 48.74 in Table 1 (p. 8). The authors also discuss task-level losses, agree to reduce repetition and narrow the primary-bottleneck claim. The reviewer retains a weak accept.

[aGUk](https://openreview.net/forum?id=UkH0vfqnDF&noteId=vzNDV0Gkvf) requests recent methods, cost attribution, sensitivity and a rationale for common scaling across modalities. The [reply](https://openreview.net/forum?id=UkH0vfqnDF&noteId=Ysuwtn2SLH) explains that each token retains its own magnitude. Four-task means beat NSNQuant and Kitty by 0.13 and 0.21 on different models, with each baseline’s own metadata and protection rules. The two-task sweep trades quality for buffer capacity and group metadata. At group size 32 the nominal 2-bit payload costs 3.016 bits per KV entry before residuals (Table 7, p. 28). A full latency and memory sweep remains missing.

[GnTf](https://openreview.net/forum?id=UkH0vfqnDF&noteId=iV37h3PEOi) asks whether lowering the norm spread actually lowers error. The [reply](https://openreview.net/forum?id=UkH0vfqnDF&noteId=oOmAfEB6uK) calibrates the uniform-noise approximation on one layer before transformation (pp. 21–23). Reducing a lower bound leaves actual error free to increase. The same reply separates the cross-runtime H20 comparison from A800 measurements. At 128K, BF16 takes 91.40 ms per output token, a matched INT2 implementation 47.89 and OScaR 48.90 (Table 15, p. 35). A [further reply](https://openreview.net/forum?id=UkH0vfqnDF&noteId=hdJ8Nn1nSK) distinguishes shared-range distortion from prior token retention and weight sensitivity work. Qwen3-14B nearly matches BF16 on three tasks. Other attention architectures remain open.

## How to use the disagreement

The [chair](https://openreview.net/forum?id=UkH0vfqnDF&noteId=eDOwEmYl4l) reverses three weak accepts over marginal novelty, attribution and uncertainty. The [decision](https://openreview.net/forum?id=UkH0vfqnDF&noteId=0gCkwVqlPe) is rejection. Single runs leave the size of a 0.12-point gain uncertain. They cannot establish that the gain is noise. To test the remaining scientific idea, stratify groups by norm disparity and channel concentration before intervention. Cross rotation and scaling within each stratum and measure restored-key error, query-weighted logit error and paired task outcomes. This could explain where scaling earns its extra cost even if its overall mean effect is small.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [oJor](https://openreview.net/forum?id=UkH0vfqnDF&noteId=EqthCFONc5) | 70 | substantive | Cross-checks model, task and group size between two tables and identifies the common setting needed to compare them. |
| [aGUk](https://openreview.net/forum?id=UkH0vfqnDF&noteId=vzNDV0Gkvf) | 60 | mixed | Asks why the same scaling applies across modalities. Other broad requests offer less insight into the underlying judgment. |
| [GnTf](https://openreview.net/forum?id=UkH0vfqnDF&noteId=iV37h3PEOi) | 70 | substantive | Separates reduced norm spread from actual error and asks for the connection to be measured. |

<!-- checked pages=1-46 reviews=all discussion=all -->
