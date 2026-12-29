# Beyond Reconstruction — Understanding Discrete Representations for Autoregressive Wearable Sensor Data Generation

Coverage | Paper: pp. 1–17 of 17 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=lhzc2cZxzb#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=lhzc2cZxzb) · [Chair](https://openreview.net/forum?id=lhzc2cZxzb&noteId=9qmb7DuTaI) · [Reject](https://openreview.net/forum?id=lhzc2cZxzb&noteId=3q5UywgJBa)

## A diagnostic survives a disputed method

For a fixed tokenizer, reconstruction supplies the decoder with the right symbols. Generating the second half of a sensor window introduces prediction errors (Table 7, p. 15). On HHAR at codebook size 128, the best reconstructor among three tokenizers has the worst generation error (p. 4). Equal vocabulary size still leaves unequal sequence representations since RQ-VAE uses two residual levels (p. 14). This example alone rules out a guarantee that the rankings transfer.

The cleanest measurement replaces just one correct symbol with a mistake the autoregressive model actually made. Comparing the two decoded sequences isolates that substitution. Embedding distance correlates positively with distortion across all fifteen settings (pp. 4–5). Real rollouts contain interacting errors. Even a perfect association in isolation would leave open which clustering rule reduces their joint cost.

HierCode clusters the frozen vocabulary, samples clusters autoregressively and refines all positions in parallel. It perturbs training clusters and adds a soft prior at inference so an incorrect cluster need not rule out the correct fine token (Eqs. 2–6). Generation MSE improves over direct fine-token sampling in 12 of 15 cells (Table 1, p. 7).

## Two checks before assigning credit

[rGJs](https://openreview.net/forum?id=lhzc2cZxzb&noteId=AGQIla3jvC) works out an upper bound. Two probability histograms differ by at most two in total absolute mass. Dividing by 50 bins as in Eq. 8 gives at most 0.04, yet Table 2 reports 0.1049 among other larger values. Density heights could behave differently. The text needs bin widths and an executable definition. The five RQ-VAE entries in Table 9 average to 0.09874, matching Table 2 to four decimals and contradicting Table 9’s 0.1021.

[2Hxk](https://openreview.net/forum?id=lhzc2cZxzb&noteId=HQPl5VqW2W) also notices these issues and asks how the two residual levels are clustered. Both reviewers catch an ablation reversing the interpretation of §5.2. For VQ-VAE, perturbation changes mean gMSE from 0.9573 to 0.9871, a deterioration (Table 3). That still beats the direct model’s 1.0207. A component can harm a winning system. The review cites Guo et al.’s image-generation method as a close precedent. Its overlap warrants checking separately before claiming novelty.

[stvU](https://openreview.net/forum?id=lhzc2cZxzb&noteId=csnHTDwl6n) distinguishes the controlled baseline from stronger alternatives on individual metrics, highlights the VAEVQ loss on WISDM and asks about geometry, tuning and total cost. Tables 7–8 permit up to 2,000 additional refinement epochs. Parallel decoding leaves this training difference intact. Tables 3–4 show why the default of sixteen clusters and noise probability 0.3 need separate validation. Only the former gets a sweep there.

## The decisive permutation

The [chair](https://openreview.net/forum?id=lhzc2cZxzb&noteId=9qmb7DuTaI) records no response and recommends rejection. Preserve both models, cluster sizes and training budget, then randomize vocabulary membership while approximately matching cluster frequencies. If random groups work equally well, a useful hierarchy could survive while geometric proximity loses its claim to explain the gain. Measure decoded mistakes as well as frequency. A change in generation MSE alone cannot separate fewer mistakes from less costly ones.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [rGJs](https://openreview.net/forum?id=lhzc2cZxzb&noteId=AGQIla3jvC) | 80 | substantive | Derives a conditional bound, checks the residual average independently and specifies a matched control. Implementation details remain unknown. |
| [2Hxk](https://openreview.net/forum?id=lhzc2cZxzb&noteId=HQPl5VqW2W) | 70 | substantive | Names a specific cross-domain precursor and questions how clustering respects residual levels. The extent of actual overlap remains unverified. |
| [stvU](https://openreview.net/forum?id=lhzc2cZxzb&noteId=csnHTDwl6n) | 60 | substantive | Uses a concrete regression to separate local wins from overall preference. Some requested sensitivity curves partly duplicate the existing sweep. |

<!-- checked pages=1-17 reviews=all discussion=all -->
