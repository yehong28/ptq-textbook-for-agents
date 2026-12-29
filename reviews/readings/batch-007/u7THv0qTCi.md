# BEYOND LOCAL RECONSTRUCTION: GEOMETRY- PRESERVING OUTPUT ALIGNMENT FOR BINARY LLM QUANTIZATION
Coverage | Paper: archived extracted text pp. 1–20 of 20 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=u7THv0qTCi) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=u7THv0qTCi&noteId=Pfn5VWvzk5)

## What the algorithm actually checks

[Figure 1, pp. 3–4](https://openreview.net/pdf?id=u7THv0qTCi#page=4) motivates the method by contrasting radial and directional perturbations under normalization. A hundred Gaussian first-block perturbations all have Frobenius norm half that of the clean representation. More distorted token cosines correlate with worse perplexity. The examples hold total error constant while directions and their downstream sensitivity vary.

[Equations 5–10](https://openreview.net/pdf?id=u7THv0qTCi#page=5) replace the teacher evaluated on already perturbed inputs with the true full-precision layer target. A second objective rewards the inner product of **unnormalized** teacher and student token Gram matrices. [Sections 4.3–4.5](https://openreview.net/pdf?id=u7THv0qTCi#page=6) propose conditional reconstruction optima for row scales, column scales and binary signs. Each coordinate either takes that change or stays put, using a gradient plus diagonal-curvature filter. Proposition 1 covers this separable test. The [final acceptance step](https://openreview.net/pdf?id=u7THv0qTCi#page=20) recomputes both the real quadratic reconstruction loss and the unnormalized affinity, so a poor diagonal approximation can reject useful proposals while the accepted steps still meet those two tests.

[Section 4.7](https://openreview.net/pdf?id=u7THv0qTCi#page=7) separately selects how many high-saliency columns get a second binary term, comparing projected Gram distances at rank 32. Only the last fully connected layer per Transformer block receives output-driven refinement. The others use ARB-RC. The reported weight rates are about 1.08–1.11 bits for LLaMA and OPT.

## What convinced the reviewers and what remained open

- [beKW](https://openreview.net/forum?id=u7THv0qTCi&noteId=L3IobqccGJ) credited all 18 perplexity and 24 task improvements over ARB-RC in [Tables 1–2](https://openreview.net/pdf?id=u7THv0qTCi#page=8). [Table 4](https://openreview.net/pdf?id=u7THv0qTCi#page=9) gives a telling LLaMA-2-7B C4 comparison. The baseline is 20.56, true-target reconstruction alone 29.12, adding the constraint 18.94 and adding the mask 17.74. But an elementwise mean squared cosine difference is at most four. The reviewer reports much larger labels in [Appendix A, Figure 2](https://openreview.net/pdf?id=u7THv0qTCi#page=14) and asks for the reduction formula. The one-term pseudocode also leaves open whether acceptance tests the combined two-term output and how many bits the varying mask actually spends in the ablations and on Qwen.
- [WPKG](https://openreview.net/forum?id=u7THv0qTCi&noteId=IurEps8eLK) asked for matched realized bits, ARB-X on downstream tasks, multiple seeds, generation and all-layer refinement. Positive multiple-choice changes can coexist with weak absolute accuracy. [Tables 5–6](https://openreview.net/pdf?id=u7THv0qTCi#page=17) show LLaMA-2-7B quantization rising from 54 to 76 minutes and peak memory from 10.8 to 12.1 GB against ARB-RC. CPU decode rates are similar.
- [qpJM](https://openreview.net/forum?id=u7THv0qTCi&noteId=MkkO2Wpcwl) identified substantial potential overlap with Hoang et al., including the target, affinity and final-layer scope. The reviewer asked for actual quantization residuals controlled for downstream sensitivity, alternative normalized measures, first-order masking, layer placement and seed and storage checks. [Table 8](https://openreview.net/pdf?id=u7THv0qTCi#page=18) already weakens a necessity claim. Changing the curvature coefficient from zero to one improves OPT-6.7B C4 16.24 to 16.18 while worsening WikiText2 14.56 to 14.59 on one seed. Qwen2-1.5B WikiText2 in Table 7 also worsens from 54.66 to 60.49 when calibration doubles from 512 to 1024 samples.

The [chair](https://openreview.net/forum?id=u7THv0qTCi&noteId=nK4Q5bzr8o) describes a matched-storage reply, further ablations, a modest benefit on OPT-1.3B and WPKG moving from 2 to 3. **No response notes are present in this archive.** These additions are chair-reported only. The decision turns on uncertain incremental value of second-order filtering despite strengthened support for the package.

## A test of the stronger geometry interpretation

Here is a constructed example extending qpJM's rescaling objection. Let the teacher be the two-dimensional identity. Let the student be a 45-degree rotation with column scales 0.1 and 0.1. Increase just the first scale to 1/√2, its reconstruction optimum. Squared reconstruction error falls from about 1.74 to 1.37 and affinity rises from 0.01 to 0.255. Both acceptance checks pass. The two student rows previously had cosine zero, matching the teacher. Their cosine now has magnitude (0.50 − 0.01)/(0.50 + 0.01), about 0.96. This is a feasible scaled sign representation. Even the joint acceptance rule can sacrifice directional agreement.

Retain the empirical correction to true-target fitting. To isolate its source, freeze the residual mask and bit count, log every accepted update's cosine error, then compare first-order, diagonal and direct normalized-distance gates on identical proposals. Count cases like the constructed one and check which gate predicts held-out loss.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [beKW](https://openreview.net/forum?id=u7THv0qTCi&noteId=L3IobqccGJ) | 70 | substantive | Distinguishes raw affinity from cosine and asks for the exact formula underlying the plot despite consistent headline wins. |
| [WPKG](https://openreview.net/forum?id=u7THv0qTCi&noteId=IurEps8eLK) | 60 | substantive | Asks to match effective bits and test generation as well as multiple choice. No independent measurement shown. |
| [qpJM](https://openreview.net/forum?id=u7THv0qTCi&noteId=MkkO2Wpcwl) | 70 | substantive | Maps the target, affinity and last-layer intervention to a specific prior method. Overlap warrants a direct comparison. |

<!-- checked pages=1-20 reviews=all discussion=all -->
