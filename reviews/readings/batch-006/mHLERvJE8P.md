# Gamma-Aware Block Rotations for MXFP4 LLM Quantization

Coverage | Paper: pp. 1–18, all extracted text including references and appendices | Reviews: 3/3 | Discussion: 9/9 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · mHLERvJE8P](https://openreview.net/pdf?id=mHLERvJE8P) · [Reject](https://openreview.net/forum?id=mHLERvJE8P&noteId=j0vioTY6tX)

## The format makes a normally invisible choice measurable

[Equations 1–6](https://openreview.net/pdf?id=mHLERvJE8P#page=3) show why offline residual rotation usually absorbs the RMSNorm affine scale into following weights. Rotation preserves norm but generally fails to commute with unequal channel multipliers. Folding them into weights can enlarge the shared MXFP4 scale. In [Table 1](https://openreview.net/pdf?id=mHLERvJE8P#page=4) one real block's scale rises eightfold and a smaller entry rounds to zero. That table uses a different weight reference per condition. The stronger functional check in Table 2 finds higher logit MSE and perplexity after fusion on three models, with mixed task accuracy.

[§4](https://openreview.net/pdf?id=mHLERvJE8P#page=5) ranks channels once by mean absolute gamma, then uses 32-channel rotations aligned to microscaling groups. A positive scalar constant inside a block commutes with its rotation. Keep that scalar in the norm and fold the remaining signed ratios into weights. [Equations 9–17](https://openreview.net/pdf?id=mHLERvJE8P#page=6) establish exact equivalence before rounding and alternate reconstruction-based scale search with quantized language-model optimization. The scalar preserves within-block ratios. Its leverage includes moving values relative to a power-of-two scale boundary. Sorting changes group membership separately.

[Table 3](https://openreview.net/pdf?id=mHLERvJE8P#page=8) shows lower perplexity than OSTQuant plus Qronos on seven models. But the [task-level ablations](https://openreview.net/pdf?id=mHLERvJE8P#page=14) vary by model. There is also a diagnostic mismatch. [Appendix E](https://openreview.net/pdf?id=mHLERvJE8P#page=17) shows Qwen3-4B's pre-MLP-only sort reduces within-block dispersion by 37.8%, while the actual global order shared with pre-attention **increases** mean dispersion by 6.4%.

## What survived the additional experiments?

- [JaRB](https://openreview.net/forum?id=mHLERvJE8P&noteId=hxFSPlAWyv) asked for the missing block-only comparator, all models and real timing against DuQuant++. The [authors](https://openreview.net/forum?id=mHLERvJE8P&noteId=H5CKJ07oFQ) report better perplexity and task mean on five of seven compared with block rotation alone, but Llama-2-7B already does slightly better on both metrics with only the block change. Identity order wins both metrics on two models. Keep tables separate. Qwen3-4B with retained G is 13.953 in one comparison and 13.207 in another. Even the Qwen3-8B OSTQuant mean differs from [Table 6](https://openreview.net/pdf?id=mHLERvJE8P#page=13). Qwen3-1.7B preparation takes 42.59 versus 8.38 minutes with different reconstruction backends. A 17.12 versus 21.15 ms decode comparison uses BF16 to isolate transform overhead. [JaRB maintained the score](https://openreview.net/forum?id=mHLERvJE8P&noteId=Y7ewEqTa9D), correctly distinguishing that from W4A4 serving. A [clarification](https://openreview.net/forum?id=mHLERvJE8P&noteId=iApFUqI5vP) and [withdrawn unrelated point](https://openreview.net/forum?id=mHLERvJE8P&noteId=nMRBdLv6d3) add no W4A4 data.
- [7z6K](https://openreview.net/forum?id=mHLERvJE8P&noteId=XOb1K7aR48) challenged the single-block example, small gains, missing uncertainty, unclear baseline variants and sensitivity to alternation, data and format. The [response](https://openreview.net/forum?id=mHLERvJE8P&noteId=nFSTeFGFPb) finds higher weight NMSE after fusion on seven models. Three rounds minimize perplexity on Qwen3-1.7B at fixed rotation steps, two maximize task mean. Changing training corpus to GSM8K preserves several advantages, and NVFP4 lowers perplexity on five tested models under differing training schedules. [Asked for wider replication](https://openreview.net/forum?id=mHLERvJE8P&noteId=Ys3KxWTvag), the [authors](https://openreview.net/forum?id=mHLERvJE8P&noteId=WANAHCYYCO) report three matched seeds across seven models. Mean perplexity improves on seven, but Qwen3-8B gains only 0.064 and loses 0.079 task points. [The reviewer remained unconvinced](https://openreview.net/forum?id=mHLERvJE8P&noteId=MurdUlBAN1). Arm-specific standard deviations cannot reconstruct the variance of paired differences.
- [1ogx](https://openreview.net/forum?id=mHLERvJE8P&noteId=XdfPsHrEXx) credited the exact construction but questioned novelty and practical magnitude. The [reply](https://openreview.net/forum?id=mHLERvJE8P&noteId=Cy24qKzALi) argues the discovery concerns fusion, and recasts gains as recovered BF16 gaps. For OSTQuant, a 32.8% recovery in perplexity accompanies just 3.3% in task gap.

The [chair](https://openreview.net/forum?id=mHLERvJE8P&noteId=drNbrqqAY5) retained concerns about comparable block-only results, uncertainty and cost.

## A stronger causal check

Cross identity versus sorted channels with full versus partial fusion under the same block rotation training budget. Log scale-bin changes and held-out functional error using the deployed ordering. Repeat with continuously adjustable scales as a mechanism control. If the scalar's benefit vanishes while sorting survives, separate benefits from discrete scale alignment and channel grouping.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [JaRB](https://openreview.net/forum?id=mHLERvJE8P&noteId=hxFSPlAWyv) | 70 | substantive | Isolates block rotation and requests matching timing. Explicitly retracts an unrelated follow-up meant for a different paper. Exclude that comment. |
| [7z6K](https://openreview.net/forum?id=mHLERvJE8P&noteId=XOb1K7aR48) | 70 | substantive | Compares effect size to new variation estimates after asking about optimization and format sensitivity. |
| [1ogx](https://openreview.net/forum?id=mHLERvJE8P&noteId=XdfPsHrEXx) | 50 | mixed | Questions incremental value of familiar ingredients. The broad novelty critique leaves the specific fusion claim largely open. |

<!-- checked pages=1-18 reviews=all discussion=all -->
