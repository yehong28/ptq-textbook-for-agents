# Optimal Formats for Weight Quantisation
Coverage | Paper: archived extracted text pp. 1–39 of 39 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 6 author responses, 3 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=pYW3WeOwHV) · ICLR 2026 · [Rejected](https://openreview.net/forum?id=pYW3WeOwHV&noteId=nWGDoqct8G)

## What can a format be optimal for?

The authors ask which *set of representable weights* to offer an optimizer. Their [general response](https://openreview.net/forum?id=pYW3WeOwHV&noteId=xWWdkIr6wH) clarifies the distinction from finding the best member of that set. [Sections 2.1–2.3](https://openreview.net/pdf?id=pYW3WeOwHV#page=3) derive two different design targets for smooth scalar sources in the high-rate squared-error approximation.

- With a fixed number of scalar levels, distribute them in proportion to the cube root of the density. [Appendix B](https://openreview.net/pdf?id=pYW3WeOwHV#page=21) gives inverse-CDF recipes. A Normal broadens by a factor √3, and a Student-t with ν degrees of freedom becomes one with (ν−2)/3. This differs from allocating equal probability to each bin.
- Under an entropy constraint with ideal coding, the same approximation gives a uniform grid. Frequent indices cost less to describe. [Section 2.3](https://openreview.net/pdf?id=pYW3WeOwHV#page=5) changes the constraint from a cardinality limit to an expected code cost. A hard byte cap needs an actual bitstream and a rule for overruns.
- [Signmax](https://openreview.net/pdf?id=pYW3WeOwHV#page=4) stores the signed extreme so the normalized maximum always lands at +1, freeing room to represent zero. [Figures 33–34](https://openreview.net/pdf?id=pYW3WeOwHV#page=36) give empirical support for blocks near 128 with several scale mantissa bits and a signmax advantage especially near three bits. Both the iid source and the approximation to the distribution after scaling matter.

## The reviewer who made the authors try vectors

[VQ1o](https://openreview.net/forum?id=pYW3WeOwHV&noteId=EZ0pHdUxUD) challenged the claim that a shared scale necessarily means variable-length coding, requested practical guidance and asked about EvoPress and GPU decoding. The [first response](https://openreview.net/forum?id=pYW3WeOwHV&noteId=vDC44cYYyo) concedes that a block can equally be described as a fixed-length vector code. Charging scale bits to the maximum in [Figure 5](https://openreview.net/pdf?id=pYW3WeOwHV#page=7) illustrates unequal effective precision. It does not make the block's physical length random. EvoPress received a citation and an expected advantage for search, without a direct comparison.

[The follow-up](https://openreview.net/forum?id=pYW3WeOwHV&noteId=Wc1s0DS6ce) reports contrary experience with vector quantization and challenges the hardware comparator. This produced the [most informative new experiment](https://openreview.net/forum?id=pYW3WeOwHV&noteId=i5wjno7LZb). At nominal three bits on iid Student-t data, relative RMS error falls from scalar Lloyd-Max 0.212 to 0.186 for pairs and 0.161 for groups of four, versus 0.150 for variable-length scalar coding. On Llama 1B, four-dimensional VQ actually records lower KL than compressed scalar coding, 0.472 versus 0.515, but pays 0.25 extra bits per weight. On 8B it trails, 0.261 versus 0.207. This is useful evidence against a universal ranking. The iid result also leaves room for better geometric cell shapes even without source correlations. The authors concede the cited decompression throughput cannot establish efficient deployment. [VQ1o explicitly moved from 4 to 6](https://openreview.net/forum?id=pYW3WeOwHV&noteId=bExjPBtGEp).

## The hidden weakness of the Fisher validation

[Appendix A](https://openreview.net/pdf?id=pYW3WeOwHV#page=18) replaces KL by the local Fisher quadratic, then deletes cross terms, then replaces each tensor's diagonal by its mean. [Equation 5](https://openreview.net/pdf?id=pYW3WeOwHV#page=5) allocates the base budget plus log₂ weight RMS plus half log₂ mean Fisher, after [assuming a common rate–distortion coefficient](https://openreview.net/pdf?id=pYW3WeOwHV#page=25). Fourfold sensitivity therefore earns one bit at equal RMS. The paper reports savings up to a quarter bit, with failures in [Figure 6](https://openreview.net/pdf?id=pYW3WeOwHV#page=8).

[HQnU](https://openreview.net/forum?id=pYW3WeOwHV&noteId=iYeWWL6A8D) asked whether Gemma's mixed attention pattern explains those failures and whether the approximations transfer across architectures. The [authors](https://openreview.net/forum?id=pYW3WeOwHV&noteId=Ebdt0SgL6S) corrected missing points, localized overprediction to early layers and reported ruling out BF16 arithmetic as its source. They leave architecture and weight sharing as hypotheses. The reviewer [maintained 8](https://openreview.net/forum?id=pYW3WeOwHV&noteId=abOvN3qa3I).

**Our check.** [Figures 11 and 13](https://openreview.net/pdf?id=pYW3WeOwHV#page=19) perturb one tensor at a time with isotropic Gaussian noise. For zero-mean noise with covariance σ²I the expected quadratic is σ² trace(F)/2. Full Fisher, its diagonal and its tensor-average diagonal give **exactly the same expectation**. Agreement in this experiment can support local trace sensitivity while leaving the two crucial simplifications untested. Compare predicted losses on actual block-rounding residuals, sign-shuffled residuals of identical magnitude and residuals permuted within a tensor. The first comparison probes cross terms, the second sensitivity alignment. Repeat at decreasing amplitude to separate curvature error from higher orders.

## Where the proxy loses the task

[ZtPY](https://openreview.net/forum?id=pYW3WeOwHV&noteId=bfemHF8dDh) requested the KL-to-accuracy link, assumptions, hardware context and SmoothQuant or QuaRot comparisons. The [response](https://openreview.net/forum?id=pYW3WeOwHV&noteId=216iqvHjt6) defends format isolation and offers correlations, leaving optimized PTQ untested. The cited [Figure 10](https://openreview.net/pdf?id=pYW3WeOwHV#page=16) shows Llama sizes. [Table 2](https://openreview.net/pdf?id=pYW3WeOwHV#page=17) already supplies a counterexample after QAT. Tensor RMS yields lower KL than tensor absmax, 0.169 versus 0.286, yet ARC Challenge accuracy is 20.1 versus 46.8. The [evaluation](https://openreview.net/pdf?id=pYW3WeOwHV#page=30) collapses all tokens beyond the teacher's top 128 into one bin. Redistributing probability within that bin is invisible.

[9Q1w](https://openreview.net/forum?id=pYW3WeOwHV&noteId=785eJlh5yp) fairly asks for the approximations and distribution fits to be justified together. The [authors correctly point](https://openreview.net/forum?id=pYW3WeOwHV&noteId=ZhHhnqMXgC) to headline LLM results in Figures 1, 6 and 7. The [chair](https://openreview.net/forum?id=pYW3WeOwHV&noteId=ERDfr95gkM) retained concerns on approximations, transfer, PTQ comparators and practicality. Its projected change for ZtPY lacks a reviewer confirmation. Keep the scalar recipes and the global allocation rule as testable starting points, with separate evidence for model behavior, packed size and inference cost.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [VQ1o](https://openreview.net/forum?id=pYW3WeOwHV&noteId=EZ0pHdUxUD) | 80 | substantive | Challenges the coding interpretation twice, brings contrary experience, obtains a vector comparison and revises the rating. The personal comparison lacks a controlled rate report. |
| [9Q1w](https://openreview.net/forum?id=pYW3WeOwHV&noteId=785eJlh5yp) | 50 | mixed | Finds a genuine dependence on appendix evidence but overlooks headline model results. Offers no discriminating check on the approximations. |
| [HQnU](https://openreview.net/forum?id=pYW3WeOwHV&noteId=iYeWWL6A8D) | 70 | substantive | Connects a family-specific exception with local versus global attention and elicits a correction. No causal comparison establishes the proposed reason. |
| [ZtPY](https://openreview.net/forum?id=pYW3WeOwHV&noteId=bfemHF8dDh) | 60 | substantive | Insists on checking KL against tasks and obtains a revealing exception. Baselines combining format and optimizer would need a factorial comparison. |

<!-- checked pages=1-39 reviews=all discussion=all -->
