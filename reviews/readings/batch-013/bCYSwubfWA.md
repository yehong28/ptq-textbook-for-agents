# RotateAttention-FP4 — A Unified Training-Free and Data-Efficient QAT Framework for Quantized Attention

Coverage | Paper: pp. 1–12 of 12 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision. No archived author replies or follow-ups

[Manuscript](https://openreview.net/pdf?id=bCYSwubfWA#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=bCYSwubfWA) · [Chair](https://openreview.net/forum?id=bCYSwubfWA&noteId=4hYuh74PDD) · [Reject](https://openreview.net/forum?id=bCYSwubfWA&noteId=Qokd0KoWQz)

## Can deterministic corrections reduce the need for adaptation?

The authors propose one FP4 attention implementation for video models of different sensitivities. They spread outliers across four adjacent 16-element quantization blocks using 64-channel Hadamard transforms for queries and keys. They remove calibrated channel means and restore the query-dependent calculation’s missing key-varying term in the logits. The key offset contributes a constant per query and cancels in softmax. Values rotate through folded projection weights. A target maximum of four for query, key and value blocks avoids a wide gap between FP4 levels. Multiplying unnormalized probabilities by 768 before their quantization protects small block scales (pp. 4–6).

For four-step Wan2.2, LoRA adapts to simulated FP4 queries, keys and values. Probabilities remain at higher precision during training and the correction uses simulated quantized keys. Inference also quantizes the probabilities and computes the correction before quantizing keys (Algorithms 1–2, pp. 6–7). Those implementation differences make recovery under the deployed computation an empirical question.

## What the comparisons measure

[rQd9](https://openreview.net/forum?id=bCYSwubfWA&noteId=zO5Ow0AKKx) sees practical fidelity gains but asks which changes beyond existing rotation and training methods matter. VBench uses one fox prompt for MiniMax and two videos for Wan in the training-free evaluation (p. 7). No component ablation or diverse quality evaluation identifies a reliable source of improvement.

[Nxu3](https://openreview.net/forum?id=bCYSwubfWA&noteId=xTNwTWKXVh) likes the shared deployment path and asks where better fidelity goes. On 40-step MiniMax, MSE against FP16 drops from 1,094.50 to 347.70 relative to SageAttention3, while VBench edges from 0.7819 to 0.7818. On conventional Wan, the proposed 0.6880 trails both SageAttention3 at 0.7007 and FP16 at 0.7712 (Table 1, p. 8). The adapted model’s 0.8669 versus 0.8607 for Attn-QAT averages six dimensions, compared with seven in Table 1. The paper gives 30 training videos and 120 updates for each method, leaving the adapted evaluation sample count unclear (pp. 8–9). A lower final high-noise expert loss with one budget cannot identify sample efficiency. Repeat training subsets and include the same four-step model without adaptation.

[HozN](https://openreview.net/forum?id=bCYSwubfWA&noteId=UwQr6bkkXG) asks for attainable hardware throughput, FP8 or SageAttention2 controls and seconds per video. Figure 2 measures noncausal attention with 24 heads of dimension 128. Throughput gains are 2.11–2.33× over FlashAttention and 0.3–1.9% over SageAttention3. The model retains FP16 in four boundary blocks of Wan and the last five of MiniMax (pp. 7–8). Neither the fallback cost nor its quality contribution appears in the kernel comparison.

## Test the proposed division of labor

The [chair](https://openreview.net/forum?id=bCYSwubfWA&noteId=4hYuh74PDD) cites the unmeasured distinction between structural and residual error alongside the missing quality and runtime controls in recommending [rejection](https://openreview.net/forum?id=bCYSwubfWA&noteId=Qokd0KoWQz). Cross deterministic corrections on and off with a ladder of adaptation budgets, holding fallback fixed. Measure how many examples each arm needs to reach the same held-out quality at matched inference cost. If both learning curves converge equally quickly despite different starting errors, the corrections may still help training-free deployment while the sample-efficiency explanation weakens.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [rQd9](https://openreview.net/forum?id=bCYSwubfWA&noteId=zO5Ow0AKKx) | 60 | substantive | Questions attribution to rotation and training and the narrow evaluation sample. No independent quality run. |
| [Nxu3](https://openreview.net/forum?id=bCYSwubfWA&noteId=xTNwTWKXVh) | 70 | substantive | Compares the size of a fidelity improvement with what happens on the final output, testing the proxy's practical value. |
| [HozN](https://openreview.net/forum?id=bCYSwubfWA&noteId=UwQr6bkkXG) | 60 | substantive | Asks for seconds per video and optimized comparators beyond synthetic attention. No independent profile. |

<!-- checked pages=1-12 reviews=all discussion=all -->
