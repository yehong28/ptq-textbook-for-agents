# PPCC: Price-Preserving Calibration Coresets for Post-Training Quantization
Coverage | Paper: extracted text pp. 1–24 of 24, including proofs and appendices. Figure images excluded | Reviews: 3/3 | Discussion: all archived notes including 10 author responses, 2 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=dbB7Ni8kVL) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=TXuklDClQf)

## What should a calibration set preserve?

When a quantizer will choose between configurations, an error common to all estimated costs may be harmless. A small error on the difference between two leading candidates can reverse the decision. [Equations 1–8 and Lemma 2.1](https://openreview.net/pdf?id=dbB7Ni8kVL#page=3) turn this into a one-sided criterion. For each pair ordered by expected forward KL on the deployment distribution, penalize contraction of its gap. Worst contraction below a unique winner's margin suffices to preserve that winner. The criterion can also penalize changes among losing options.

The practical selector is several approximations away from this ideal.

- [Proposition 2.2 and Assumption 3.2](https://openreview.net/pdf?id=dbB7Ni8kVL#page=4) retain a layerwise quadratic price. Pull transformed weight perturbations and output curvature back to a shared input coordinate. Each sample contributes uncentered second moments. Freeze the candidate responses before selection. [Appendix C.1](https://openreview.net/pdf?id=dbB7Ni8kVL#page=18) places dropped couplings and higher derivatives in a residual. Its empirical correlations of .910 and .962 concern a trace proxy and single-linear-layer perturbations on two small models.
- [Theorem 3.1 through Lemma 4.1](https://openreview.net/pdf?id=dbB7Ni8kVL#page=5) separate source shift, finite sampling and compression by an inequality. Only the last is controlled by matching the observed pool. Channel weights are half the range of candidate diagonal responses. An off-diagonal residual remains. [Figure 4](https://openreview.net/pdf?id=dbB7Ni8kVL#page=21) reports its median at .085–.088 times the weighted absolute discrepancy on Llama-1B. This compares terms in an upper bound, leaving the tightness against actual distortion open.
- [Algorithm 1 and Theorem 4.2](https://openreview.net/pdf?id=dbB7Ni8kVL#page=8) greedily minimize expected final squared discrepancy under uniform completion without replacement. The correction penalizes large centered feature norms. For a pool of at least four and budget up to half the pool, the achieved weighted squared discrepancy is at most the conditional mean for random subsets. This guarantee stops before rankings, KL and accuracy.

[Figure 2](https://openreview.net/pdf?id=dbB7Ni8kVL#page=9) compares 32 allocations with eight INT3 and eight INT4 blocks on Llama-3.2-1B, drawn against a 9,646-sequence C4 pool. Winner recovery is 96%, 100%, 100% at 8, 16, 32 samples. [Table 2](https://openreview.net/pdf?id=dbB7Ni8kVL#page=21) illustrates why deployment needs separate evidence. Llama-8B granularity selection improves perplexity from the best baseline's 13.1343 to 8.5125 while losing the task average to ZipCal, 62.468 versus 63.969.

## Which reviewer question found the failure?

**[vftk](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=H4uUbFor6u)** questioned the prominence of source and sampling theory, absent curvature and pipeline details, and missing mixed-precision comparisons. The [setup reply](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=yOAUvXoP54) identifies PricePTQ as allocator, scales in the budget, 3.25 bits except 3.5 for granularity and the same coreset for final fitting. [Curvature details](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=clXT7TwlcO) specify empirical Fisher on 64 C4 sequences. Four model-sampled labels per token instead gave .993 Spearman correlation in sensitivities. [vftk raised the score](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=7Kx4oKuSWX) and asked the decisive second question. What happens when other allocators themselves receive the same coreset?

In the [crossed experiment](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=BpqbVNSjCP), Llama-8B at 3.25 bits improves from 61.22 to 61.62 with AMQ and from 60.47 to 61.88 with PricePTQ. HIGGS improves perplexity from 18.94 to 15.82 while accuracy **falls from 59.83 to 52.10**. The authors attribute this to perturbation signals near measurement noise. HIGGS fits negative sensitivities for 89/224 layers and assigns two bits to 96 layers, versus 0–23 negatives and 10–35 two-bit layers on three random sets. Their [reminder](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=zwSAXEZLLV) has no further reviewer adjudication. The reported revised pipeline description is absent from the archived [Appendix E.2](https://openreview.net/pdf?id=dbB7Ni8kVL#page=23).

**[mQVJ](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=1IVeru8ftL)** requested a factorial ablation and challenged frozen responses under refitting. [At eight samples](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=2wYe1J68WL), standard, weighted, corrected and full herding recover 75%, 77%, 93%, 96%. The correction explains most of that gain. Weighting alone sends Llama-8B perplexity to 29.27 even as its task average narrowly leads at 61.92. The reply's full-method Kendall values .955–.962 differ from §5.1's .9677–.9718. [Refitting GPTQ or AWQ](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=KpeKszAlCz) on PPCC and three random sets leaves the winner unchanged and Kendall at least .975 on 32 held-out WikiText sequences in the 1B test. This is a useful local diagnostic for §5.2, where the frozen-response proof no longer directly applies. No reply follows the [summary](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=AU5zp1dnnm).

**[cFX9](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=V17xwiZR22)** valued the decomposition but questioned scale, weaker Qwen gains, overhead and MoE. The [response](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=micJ3IuqG3) reports Qwen3-32B reasoning means 1.75 and 1.84 points above the best baseline at 2.75 and 3 bits, 12–14 H100 minutes for 8B selection and a proposed per-expert extension with routing drift unresolved. Its claim of winning all Qwen-8B Instruct settings conflicts with [Table 4](https://openreview.net/pdf?id=dbB7Ni8kVL#page=23), where CoverCal narrowly wins transformation selection. [Score retained](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=A9E8N2nGFY), [authors acknowledged](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=HvTkMj8o33).

## Textbook consequence

The [authors' closing summary](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=2vkkDKIOy6) stresses AMQ transfer. The [chair](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=7R8AqYvIn5) explicitly weighs the HIGGS failure, rebuttal-only evidence, uncertain bound tightness and narrow generality in recommending rejection. Teach calibration quality as a property of the next estimator. Cross the sets used for allocation and fitting independently. Before allocating, measure perturbation signal relative to repeated-evaluation noise and record layerwise sign changes. If higher precision in that measurement rescues HIGGS while the coreset stays fixed, the review has identified a measurement failure distinct from poor moment matching.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [cFX9](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=V17xwiZR22) | 60 | substantive | Calls out a weaker result on one family and requests scale and overhead evidence. The final acknowledgment is terse. |
| [vftk](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=H4uUbFor6u) | 70 | substantive | Pursues whether the theory and pipeline apply beyond one selection mechanism after the authors supply clarifications. |
| [mQVJ](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=1IVeru8ftL) | 70 | substantive | Questions whether frozen responses remain valid under refitting and proposes a factorial test of the correction. |

<!-- checked pages=1-24 reviews=all discussion=all -->
