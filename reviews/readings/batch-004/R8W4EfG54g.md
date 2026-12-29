# OptQuant / OPTQ · When does a better direction pay for an extra matrix?

ICLR 2027 · [manuscript](https://openreview.net/pdf?id=R8W4EfG54g#page=1) · [reject](https://openreview.net/forum?id=R8W4EfG54g&noteId=jYiDmkFJi2). The catalog says OPTQ. The text calls this method OptQuant and uses GPTQ as one of its parts.

## What the authors wanted to predict

[Sections 2–3](https://openreview.net/pdf?id=R8W4EfG54g#page=2) ask whether the operator about to consume a tensor can tell us, before an expensive run, where to spend effort. For a fixed linear layer, activation error e produces squared local output error eᵀWᵀWe. That identity needs no token calibration. Equation 1 adds a ridge to its right hand side. As [p. 14](https://openreview.net/pdf?id=R8W4EfG54g#page=14) explains, this stabilizes singular problems. The extra term penalizes raw error, so the regularized form is a different objective. Nor does the identity cover simultaneously changing W and its input or the rest of the network.

The distinction between size and direction is valuable even though the title suggests a conservation law. With grid {0, 1}, x = (.49, .49) and W = [1, 1], nearest rounding to (0, 0) gives squared raw error .4802 and squared output error .9604. Choosing (0, 1) gives .5002 and .0004. The grid stayed fixed and **both** quantities changed. Also, a diagonal metric with entries 1 and 10 leaves coordinatewise nearest rounding optimal on a product grid despite being anisotropic. What matters for this example is the cross term. Δ²/12 is a distributional model.

[Proposition 1](https://openreview.net/pdf?id=R8W4EfG54g#page=13) uses white, equal-variance, zero-mean residuals to compare sequential feedback with an arithmetic/geometric mean bound. Fast Mode rounds 128-wide blocks and feeds back across blocks. Nonuniform levels and clipping can change the residual distribution. The evidence for feedback includes experiments, independent of whether this bound transfers. [Pages 8 and 19](https://openreview.net/pdf?id=R8W4EfG54g#page=19) report downstream distortion relative to RTN of .105 for rotation, .687 for feedback and .024 together. The top tenth of directions receives 12.4% of energy at baseline, 10% with rotation, 1.6% with feedback and .7% together. The predicted down-projection gain of 11.5–13.8 dB becomes 1.7–4.5 dB measured. The claim about all 273 modules depends on Figure 2. The archive has its caption and the accompanying argument. The plot could not be recovered from the original PDF, so the disputed down and key points remain unresolved.

## Which parts are really free?

The weight path uses GPTQ with calibration inputs, block Hadamards and Gaussian Lloyd–Max levels. [Experimental setup](https://openreview.net/pdf?id=R8W4EfG54g#page=6) uses 32 WikiText chunks for the joint runs and 128 for weight-only. Keys use centering from eight chunks and a per-head transform. Values use RTN in the chosen configuration. Only the activation operator is calibration-free. Optional ROTA-STE fits output and down transforms for 120 steps. The broad comparison to learned rotations also needs qualification. [QuaRot has a fixed choice](../d/ogO6DGE6FZ.md).

The strongest comparisons depend on the regime. [Table 1](https://openreview.net/pdf?id=R8W4EfG54g#page=6) reports Llama-2-7B perplexity 5.72 against ReSpinQuant 5.74 at four bits and 6.93 against 8.57 at three. [Table 8](https://openreview.net/pdf?id=R8W4EfG54g#page=28) reruns a subset of the baselines. Even changing evaluation batch size from 32 to 64 changes ARC-e from 75.59 to 77.48 in [Table 5](https://openreview.net/pdf?id=R8W4EfG54g#page=16). The reported reasoning retention in [Table 4](https://openreview.net/pdf?id=R8W4EfG54g#page=8) needs the task denominator. There is no OptQuant GSM8K score at the quoted 1,090 seconds per problem. At four bits the needle test is saturated around .96. The learned transform is also slightly worse on the [70B example](https://openreview.net/pdf?id=R8W4EfG54g#page=18), 3.4868 against 3.4781.

**A diagnostic worth borrowing.** [Page 16](https://openreview.net/pdf?id=R8W4EfG54g#page=16) documents a bug in the authors' implementation of a QuaRot baseline. Eight KV heads of width 128 give 1,024 channels. Reshaping to width 4,096 joins four tokens without a shape error at length 2,048. Fixing the baseline moves perplexity from 10.881 to 8.877. Test a prime sequence length and perturb one token after projections with fixed scales. Inspect adjacent tokens' codes before attention. A shape test on a convenient multiple can certify the wrong grouping.

## Negative predictions also need calibration

[Proposition 3](https://openreview.net/pdf?id=R8W4EfG54g#page=14) gives temporal feedback gain ρ²/(1−κ) under its noise model, optimized at ρ/(1−κ). A mean lag correlation of .05 cannot simply be squared to recover a mean gain. [Figure 6's reported](https://openreview.net/pdf?id=R8W4EfG54g#page=24) 5.7% of heads at or above .33 alone imply a mean square of at least .0062, exceeding .0025 even before boundary terms. The actual weak result for the tested temporal method is useful. It leaves room for heterogeneous effects. The diagnostics also missed a value failure. [Pages 9 and 17](https://openreview.net/pdf?id=R8W4EfG54g#page=17) report perplexity 2,325.67 from value centering alone and turn to crest factor. The 82% zero rate in [Figure 3](https://openreview.net/pdf?id=R8W4EfG54g#page=20) applies to 21 high-crest heads out of 256 sampled, versus 17% in 223 low-crest heads. It is unsafe to apply 82% across the cache. [Table 11](https://openreview.net/pdf?id=R8W4EfG54g#page=29) shows 11.42 to 7.162 at K4V2 for the combined value intervention.

## What the reviewers separated

* [W5HM](https://openreview.net/forum?id=R8W4EfG54g&noteId=MpYWXT0gRO) praises the unified view and the three-bit performance. The missing denominator is a dense per-module activation factor, plus a nonuniform representation and no timed low-bit inference path. [Table 13](https://openreview.net/pdf?id=R8W4EfG54g#page=29) lists 3.34 GB of four-bit weights plus 26.5 GB of FP32 factors or 13.2 GB of FP16 factors, compared with 12.95 GB of FP16 weights. [Page 18](https://openreview.net/pdf?id=R8W4EfG54g#page=18) estimates 365 GB of factors at 70B. W5HM explicitly asks for uniform grids and prefill/decode including the factors.
* [8w2q](https://openreview.net/forum?id=R8W4EfG54g&noteId=7neVFIJWPP) values the operator analysis and breadth. They ask which blockwise results inherit the theory, how often clipping occurs, how a calibration-based activation comparator fares, and how much credit feedback deserves. They also distinguish whole-pipeline training and calibration from one operator, and ask for reproducibility and clearer related work. The archived discussion never settles the assumption checks.
* [oTTA](https://openreview.net/forum?id=R8W4EfG54g&noteId=IeWWn8dIYx) sees a potentially original dynamic activation correction. They question the transforms that also alter the cells, ask what ruled out other axes, and ask about buying finer resolution directly. Some requests reflect presentation gaps. Qwen results already existed in the appendix, Lloyd–Max applies across weights, and the extra learned pair of transforms is optional.

## The answer changed the attribution and the price

The sole [author response, to oTTA](https://openreview.net/forum?id=R8W4EfG54g&noteId=W6eixYhU8p) corrects the interpretation of [Table 14, L6](https://openreview.net/pdf?id=R8W4EfG54g#page=30). Its 5.780 to 5.722 step had credited companding. On Llama-2-7B W4A4KV4 the new experiment varies the scale group as well.

| Activation choice | No feedback | Feedback |
|---|---:|---:|
| Uniform, per token | 6.06 | 5.82 |
| Uniform, groups of 128 | 5.80 | 5.70 |
| Lloyd–Max, groups of 128 | 5.79 | 5.69 |

Feedback earns .24 with coarse scales and .10 with finer ones. Just changing scale granularity earns .26 before feedback. The residual gain from changing levels at fixed group size is .01 either way. A5 with groups of 128 gives 5.65 without feedback if supported. Scale metadata and kernels must still be priced. For **weight-only** quantization the last companding step is small at W4 (5.59 to 5.56), large at W3 (6.60 to 5.86) and rescues W2 (1.8 × 10⁵ to 8.46). One cannot remove it throughout the pipeline based on W4 activations.

The response also reports three more MoEs, a revised training-free variant matching learned results on five models, and an instructive failed transform. Optimizing the pivot sum reaches its theoretical bound while raising kurtosis and worsening realized distortion by 1.3–2.7 dB. These are rebuttal reports. The archived submission still separates 5.848 training-free from roughly 5.714 learned in the ladder.

The authors **withdraw** the 16.5% overhead from a single 4,096-wide, 32k-token example. On B200 they now report that relocation alone costs 3.9–6.7 times the layer FP16 GEMM at 8k prefill and 9–30 times at batch-one decode. Their revised INT4 factors alone take 1.1–1.5 times the four-bit weight memory. Neither measurement establishes end-to-end speed. [oTTA's follow-up](https://openreview.net/forum?id=R8W4EfG54g&noteId=PbxrATwqe0) explicitly credits W5HM for changing how they weighed the overhead and also disputes the generality of Figure 2. The [chair](https://openreview.net/forum?id=R8W4EfG54g&noteId=eefd2TrWRa) cites writing, claims and limited comparisons. The short decision does not establish a single decisive objection.

**Transfer.** Cross the proposed correction with the easiest change to the representation. Report the residual gain at each operating point, test whether a simpler arm reaches the same quality, and price both on the target path. Keep a discovery about error geometry even if its implementation loses.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [W5HM](https://openreview.net/forum?id=R8W4EfG54g&noteId=MpYWXT0gRO) | 60 | substantive | Identifies a missing dense factor in storage accounting. No later evidence shows how much the reviewer discounted it. |
| [8w2q](https://openreview.net/forum?id=R8W4EfG54g&noteId=7neVFIJWPP) | 60 | substantive | Asks which blockwise results the theory covers and how often clipping changes the setting. |
| [oTTA](https://openreview.net/forum?id=R8W4EfG54g&noteId=IeWWn8dIYx) | 70 | substantive | Identifies moving quantization cells as an alternative explanation and revisits whether the overhead is worth the gain. |

<!-- checked pages=1-30 reviews=all discussion=all -->
