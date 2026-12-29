# Which part of OmniQuant earned the gain?

[Return to the implementation](../OmniQuant.md) · [ICLR 2024 submission 1585](https://openreview.net/forum?id=8Wuvhh0LYW) · [Paper](https://arxiv.org/abs/2308.13137v3)

**Scope.** I read all five official reviews and all 30 other local notes, comprising 22 author responses, six reviewer comments, one chair report and one decision. The discussion comes from the local early-cycle notes archive, with signatures checked against its matching records. I checked excerpts of the [March 2024 paper](https://arxiv.org/abs/2308.13137v3), including the training settings on p. 7 and tables on pp. 8–9, 14–17 and 20–22. I did not read all 25 pages for this pass, inspect the original submission version, or verify figure curves. This is a supplement to the code walkthrough. Textbook queue row 1653 remains outside this file's coverage accounting.

## Reviewer evidence

Percentages express rough confidence that a person led the reasoning. They cannot identify who drafted, translated or assisted the text. I found no explicit workflow disclosures or provenance flags in these notes. Substance is assessed separately. A follow-up supplies evidence for its author's one row.

| Reviewer | Human-led | Substance | Specific evidence and limits |
|---|---:|---|---|
| [WDuc](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=iDiUKY61tl) | 80% | Substantive | Corrects a mismatch between activation and weight clipping, then identifies a confounded rebuttal comparison and returns to question the family-specific result. This sustained exchange supports situated judgment. Drafting remains unknown. |
| [PTbL](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=c50MBXpnem) | 70% | Substantive | Proposes explicit identity initializations, alternating updates and a controlled change to softmax precision. These tests separate mechanisms. The later acknowledgment does not specify which evidence changed the judgment. |
| [FuSa](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=I4ox934Ez5) | 70% | Substantive | Names a competing table, models, precisions and corpora and corrects an evaluation name. The comparison is checkable, though unequal bit budgets complicate the claim and the follow-up is general. |
| [ZyAK](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=wKCbLSlSOB) | 60% | Substantive | Distinguishes search from gradient learning and retains a generalization concern after seeing more tasks. The remaining concern lacks a numerical criterion. Little process evidence is visible. |
| [ngyH](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=CNUxdOX1PU) | 60% | Mixed | Asks for quantitative cost and a strong kernel comparison, yet misdescribes LET as hardware scheduling and extends LWC to activations. The reviewer acknowledges the additional benchmarks without clarifying those mistakes. |

## WDuc forced a cleaner comparison

The [first answer](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=NV2eUKV4eA) acknowledges confusion about which operand LLM-QAT discussed. The revised [Table A14 and Figure A5 caption](https://arxiv.org/pdf/2308.13137v3#page=20) compare substituting PACT or LSQ for weight clipping. On LLaMA-7B W4A4 the WikiText-2 perplexities are 18.25, 15.03 and 11.26 for PACT, LSQ and LWC. One changing range in a selected channel cannot establish why each alternative converged differently.

The [initial comparison](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=VeO8sm9i3K) put the full system against Outlier Suppression+ (OS+). [WDuc pointed out](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=nw1QzsAplF) that this comparison included “both the LET and weight clipping.” [The authors isolated LET](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=HrjzzDJZoC). On LLaMA-1-7B W4A4 average accuracy went from 48.43 for OS+ to 48.83 for LET and 52.65 for LET plus LWC. Only 0.40 of the 4.22 points separates these transformation strategies alone. On OPT-6.7B the corresponding scores were 42.57, 51.14 and 58.29. The family changes the interpretation.

[The reviewer raised the rating and asked why](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=FGUW9HJX6v). [The authors' five-sample example](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=MjIUVdpgis) shows more stable top channel indices in OPT block eight. Index stability does not establish magnitude stability or causality. A stronger test would compare rank overlap and amplitude variation by layer, then predict held-out LET gain for each family. The separate [initialization and alternating-training reply](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=f1MozaKj6A) overlaps PTbL's evidence. [The author reminder](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=oMhCv7iCSl) adds no experiment.

## PTbL separated initialization, position and precision

The [design answer](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=9zw0adNPKD) distinguishes gradient fitting and attention scaling from earlier OS+ search. The [position ablation](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=zWFR7BwXy8) appears in [Table A5](https://arxiv.org/pdf/2308.13137v3#page=15). Removing the first norm-to-QKV transform raised average perplexity from 12.87 to 19.87. Removing the Q/K pair raised it to 13.34. The removal study measures marginal effects with the other components present.

[The softmax and initialization answer](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=5ErGuSizaw) reports 12.91 at 8-bit probabilities versus 18.80 at 4-bit. [Tables A6–A8](https://arxiv.org/pdf/2308.13137v3#page=15) also complicate the claim that joint training always wins. Alternating for twice the epochs gave slightly lower perplexity, 12.80 versus 12.87, and slightly lower accuracy, 52.50 versus 52.65. No repetitions establish the stability of these differences. The exchange ended with a [reminder](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=Ut7PVG9F0E), [positive update](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=SI9nMkLPey) and [acknowledgment](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=SNo73h5TcQ).

## FuSa and ZyAK asked different generalization questions

[FuSa's answer](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=R4tBpF9NNU) adds MMLU, a Vicuna MT-Bench comparison and discussion of sparse alternatives. Against AWQ the response lists 70 wins, 225 ties and 65 losses. The quoted 51.8% resembles wins among decided comparisons, 70/135 ≈ 51.85%. Wins among all 360 comparisons are 19.44%. [Table A15](https://arxiv.org/pdf/2308.13137v3#page=21) lists unequal average bits. At 4.16 bits OmniQuant scores 5.77 on WikiText-2 and 7.21 on C4. SqueezeLLM at 4.07 bits scores 5.79 and 7.20. The ordering depends on corpus. After [a reminder](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=TcOpZxlCwO), [FuSa retained the positive rating](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=rPlEUOaUpy), followed by [author thanks](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=7XkONwRExd).

[ZyAK's first answer](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=wFnxdAnW0S) discusses the optimization difference. [The second](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=za2mI1rjZ9) cites smaller calibration sets and MMLU. [Table A11](https://arxiv.org/pdf/2308.13137v3#page=17) gives W4A4 C4 perplexity 14.84 with 16 samples and 14.61 with 128. [Table A16](https://arxiv.org/pdf/2308.13137v3#page=22) gives W4A4 MMLU 26.93 versus FP 38.41. These observations offer limited transfer evidence. They leave a training-versus-held-out learning curve unresolved, as reflected in [the final concern](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=vrD6H5Ci0l). [The reminder](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=TIawWtCq4D) supplies no further test.

## ngyH separated a kernel from a fitting algorithm

[The correction](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=glIirxr6Yy) explains that LET changes tensor ranges. [The latency answer](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=cOf4bfm6nW) reports LLaMA-7B 4-bit throughput of 134.2, 91.30 and 155.4 tokens/s for MLC-LLM, GPTQ and AWQ kernels. Uniform weight formats may permit several implementations. Those different speeds cannot rank their calibration algorithms. [The reviewer credited the benchmarks](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=X28oAIWP67) and [the authors acknowledged the update](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=Qni2nuivQc).

## What survives a stricter reading?

The [revision list](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=YV1oX701CV) dates added comparisons and ablations to rebuttal. [The general answer](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=D6esYYnEi2) presents the combination table now in [Appendix A3, Table A2](https://arxiv.org/pdf/2308.13137v3#page=14). These are repeated observations. [The chair](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=Z0Ew4eZyuP) credited added comparisons while noting limited novelty. [The decision](https://openreview.net/forum?id=8Wuvhh0LYW&noteId=z1dXvrnUxT) was spotlight acceptance.

Keeping substantive reviews at 70% or above retains WDuc, PTbL and FuSa. The need to isolate LET, check softmax precision and compare effective bits survives. The other threads' measurements remain author reports. Neither agreement among reviewers nor their estimated provenance establishes independent replication.
