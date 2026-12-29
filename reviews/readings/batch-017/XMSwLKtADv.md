# Rethinking Numerical Stability in Hessian-Based PTQ — Accumulation-Order Sensitivity

Coverage | Paper: pp. 1–35 of 35 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 16 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=XMSwLKtADv#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=XMSwLKtADv) · [Chair](https://openreview.net/forum?id=XMSwLKtADv&noteId=K4PH8ubyxA) · [Accept](https://openreview.net/forum?id=XMSwLKtADv&noteId=hj6Ex63iEa)

## Fixing the data still leaves a hidden choice

The exact input Hessian is a sum over calibration examples. Permuting 128 WikiText-2 sequences should leave that statistic unchanged. In floating point each partial sum changes the next rounding error. GPTQ then uses a damped inverse to compensate later columns for earlier rounding decisions. Across six models and four algorithms, ten permutations of one set produce a larger standard deviation of eight-task mean accuracy than ten independently sampled sets in 5 of 24 INT4 and 8 of 24 INT3 configurations according to §3.2. On Qwen3-8B INT3, GPTQ beats GPTAQ in seven matched permutations and loses in three (Figs. 2–3, pp. 4–5).

With unquantized activations fixed, GPTQ’s relative Hessian differences grow by a geometric mean of 83.62× after inversion on Llama-3.2-1B. In complete INT3 runs 14.9% of integer codes differ on average across modules (pp. 7–8, 19–22). These measurements leave a gap. Large relative amplification of a tiny perturbation could still flip very few codes locally.

## The reviews identify where the discrepancy grows

[QQpi](https://openreview.net/forum?id=XMSwLKtADv&noteId=prClUgI4CH) asks how much comes from within-layer compensation. [Table R1](https://openreview.net/forum?id=XMSwLKtADv&noteId=hRzVYFJa9Y) is the key experiment. Replay identical block inputs under different accumulation orders and just 0.039% of Llama-3.2-1B codes differ. Make layer 2 alone order-sensitive and allow the later blocks to inherit its outputs. Now 13.17% differ across the model, approaching 14.94% with every layer sensitive. The [alternative summation comparison](https://openreview.net/forum?id=XMSwLKtADv&noteId=wEWhfiMXWB), [precision audit](https://openreview.net/forum?id=XMSwLKtADv&noteId=KOva8W4jGC) and [ablation](https://openreview.net/forum?id=XMSwLKtADv&noteId=M6vrptOWAN) also answer QQpi’s technical objections. [QQpi raises the rating to 3](https://openreview.net/forum?id=XMSwLKtADv&noteId=0fnOTqSqEh) while questioning algorithmic novelty. The [authors](https://openreview.net/forum?id=XMSwLKtADv&noteId=kAhhXzqIMc) claim the diagnosis as their contribution.

[ykNV](https://openreview.net/forum?id=XMSwLKtADv&noteId=whVTNW7hE6) questions generality from one set and the bundled intervention. [Four fixed sets](https://openreview.net/forum?id=XMSwLKtADv&noteId=7gMa6HR2sj) show positive within-set dispersion throughout, with another reversal on Llama-3.2-1B. [Removing individual changes](https://openreview.net/forum?id=XMSwLKtADv&noteId=r9vJBrRgTQ) reveals that compensated additions cannot recover rounding losses from repeated normalization. [Matching the FP64 control](https://openreview.net/forum?id=XMSwLKtADv&noteId=ZOOx0EQFeU) eliminates both small-model GPTAQ dispersions previously reported in Table 2 (p. 9). In one GPTQ example two of 8192² entries still differ after conversion to FP32.

[Qn3n](https://openreview.net/forum?id=XMSwLKtADv&noteId=Yp6KTTPExn) asks whether this matters given small perplexity changes, noisy tasks and familiar sampling variance. The [authors](https://openreview.net/forum?id=XMSwLKtADv&noteId=xVpnt5C2Xq) distinguish fair comparison from improving average quality. [Nested repeats](https://openreview.net/forum?id=XMSwLKtADv&noteId=a4Iir0b8PJ) estimate substantial within-set variance from just four sets. [Fifty-run comparisons](https://openreview.net/forum?id=XMSwLKtADv&noteId=k3i6PAdmDA) find smaller ordering dispersion than resampling on both small models, yet exactly one model is right on roughly a fifth of questions across pairs of ten reordered runs. [Task-size comparisons](https://openreview.net/forum?id=XMSwLKtADv&noteId=yRE7FS9s9B) suggest changes extend to large tasks. [Single-product and tree controls](https://openreview.net/forum?id=XMSwLKtADv&noteId=QsGqNOJvq6) retain variability. The reply’s count of 34 lower-dispersion cases leaves 14 others, whereas §3.2 explicitly counts 13 higher cases. Avoid inferring the missing comparison by subtraction.

## What to retain

The [chair](https://openreview.net/forum?id=XMSwLKtADv&noteId=K4PH8ubyxA) supports [acceptance](https://openreview.net/forum?id=XMSwLKtADv&noteId=hj6Ex63iEa) for a reproducibility finding. Stabilized accumulation includes method-specific scaling, normalization and reduction controls. It yields identical weights across ten permutations in 20 of 24 INT3 settings (p. 23). The 5% time premium covers fused GPTQ on one model and GPU (Table 5, p. 26). To diagnose seemingly disproportionate effects, interrupt propagation, then reintroduce one perturbation upstream. Report order and set variation separately even after the fix.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [ykNV](https://openreview.net/forum?id=XMSwLKtADv&noteId=whVTNW7hE6) | 60 | substantive | Identifies two bundled choices and asks for a repeat across fixed sets. |
| [Qn3n](https://openreview.net/forum?id=XMSwLKtADv&noteId=Yp6KTTPExn) | 60 | substantive | Differentiates ordinary sampling variation from a meaningful numerical effect. Limited direct checking. |
| [QQpi](https://openreview.net/forum?id=XMSwLKtADv&noteId=prClUgI4CH) | 70 | substantive | Targets within-layer compensation and revisits the contribution after seeing an identical-input replay. |

<!-- checked pages=1-35 reviews=all discussion=all -->
