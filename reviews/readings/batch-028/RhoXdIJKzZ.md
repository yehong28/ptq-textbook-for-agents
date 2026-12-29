# QuantaSpike — Short-Window Spike-Driven Quantization for Large Language Models

Coverage | Paper: pp. 1–17 of 17 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: no archived chair report and no archived decision

[Manuscript](https://openreview.net/pdf?id=RhoXdIJKzZ#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=RhoXdIJKzZ) · Chair and decision unavailable

## Which review belongs here?

QuantaSpike allows up to three signed residual firing steps with a power-of-two magnitude per event. A value unusually far from a token’s median and sufficiently large in absolute terms can also fire once at onset (Eqs. 3–16, pp. 3–5). On Llama-2-7B, removing onset increases perplexity from 5.779 to 6.039. Retaining onset but removing the magnitude gate is markedly worse at 39.470 (Tables 10–11, p. 16). Precise admission matters more in this example than having the extra step.

[FGw6](https://openreview.net/forum?id=RhoXdIJKzZ&noteId=EKWeRYnb0m) describes ACT-SNN, its BA-SIF neurons, basis transformation and default eight relaxation steps. Those identifiers and the proof question fit [ACT-SNN](https://openreview.net/pdf?id=TlO7NHkqAg#page=1). Its [VmUZ review](https://openreview.net/forum?id=TlO7NHkqAg&noteId=VDSttlUyYb) has the same four prose fields, character for character. The numerical ratings differ, 1 here and 3 there. Treat FGw6 as misplaced and exclude it from substantive votes on this paper, even where a generic hardware concern could apply. The duplication establishes neither reviewer identity nor AI use. The local catalog records a withdrawal. No response, chair report or decision note is archived. The reason for withdrawal is unknown.

## A concrete contradiction about deployment

[yKLg](https://openreview.net/forum?id=RhoXdIJKzZ&noteId=dVulzkn4l8) connects the token-dependent group gain in Eqs. 6 and 16 with the offline folding into weights in Eq. 18. Take two tokens with different non-outlier maxima in one group. For a nonzero weight column, multiplying by the first gain and multiplying by the second produce different columns. A single fixed column cannot implement both prescriptions. Page 12 describes token-dependent gains and recomputing median statistics. Page 13 describes fixed gains and statistics. Specify the executed version before costing it. Table 9 projects energy for one linear operation and even borrows smaller-model firing statistics for two larger models (pp. 15–16).

The same reviewer names a closely related multi-threshold neuron. Compare it using identical scales, outlier admission and event payload. Counting timesteps alone conceals information carried by the exponent. A separate arithmetic check changes a headline ordering. Qwen3 Uniform’s five Table 7 accuracies average 69.014, supporting 69.01 over Table 3’s 70.01. QuantaSpike’s 69.41 then moves ahead. This resolves the average from printed cells, leaving run provenance open.

[ki4b](https://openreview.net/forum?id=RhoXdIJKzZ&noteId=Pc59v1TCWk) asks about online scaling, individual outlier handling, nonlinear operators and actual energy. These concerns survive. Two factual objections need qualification. Table 6 tests group size and residual steps on newer models, and Appendix G on p. 17 discloses LLM help with literature retrieval, editing and plotting scripts. Whether that placement met formatting rules is a separate question.

## Filtering the evidence

Even after excluding the misplaced review and correcting overlooked appendix material, the unpriced variation in gain remains. A persuasive test would compare static and dynamic implementations on the same inputs, reporting accuracy, scaling work and end-to-end latency together. This would distinguish a working representation from a working execution claim.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [FGw6](https://openreview.net/forum?id=RhoXdIJKzZ&noteId=EKWeRYnb0m) | 50 | misplaced | Four fields match a review of the paper actually named in this note. Placement fails while authorship of the reasoning remains indeterminate. |
| [yKLg](https://openreview.net/forum?id=RhoXdIJKzZ&noteId=dVulzkn4l8) | 80 | substantive | Recomputes a ranking reversal and demonstrates an incompatibility between two equations. Neuron equivalence still needs a controlled comparison. |
| [ki4b](https://openreview.net/forum?id=RhoXdIJKzZ&noteId=Pc59v1TCWk) | 50 | mixed | Raises execution coverage and scaling issues but misses a disclosure and a limited sensitivity study in the archived appendix. |

<!-- checked pages=1-17 reviews=all discussion=all -->
