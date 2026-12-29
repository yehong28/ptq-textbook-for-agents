# Rotation Invariant Quantization for Model Compression

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 5 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=CXjz7p4qha#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=CXjz7p4qha) · [Chair](https://openreview.net/forum?id=CXjz7p4qha&noteId=O485ShdFyi) · [Reject](https://openreview.net/forum?id=CXjz7p4qha&noteId=RDYkVAjESd)

## Which part of the quantizer is invariant?

RIQ searches for the smallest stored model satisfying a bound on cosine distance between original and quantized outputs. Layer norms and a shared parameter set the bin widths, with a floor to prevent unbounded precision. An entropy coder then compresses the indices (Eq. 2 and Algorithm 1, pp. 4–6). Table 2 on p. 9 reports 19.4× compression on dense VGG and 52.9× on a previously pruned model, with respective top-1 drops of 0.29 and 0.39 points relative to separate checkpoints. The latter includes sparsity already present before RIQ. I did not inspect the supplemental code or externally linked synthetic plot.

[qJtZ](https://openreview.net/forum?id=CXjz7p4qha&noteId=fhz0No7vIA) challenges the asymptotic norm approximation, random rotation surrogate and move from layer costs to final deviation. The [authors](https://openreview.net/forum?id=CXjz7p4qha&noteId=A22jNMQDQa) clarify the fixed radius of the ring of possible rotations and [restrict Lemma 1](https://openreview.net/forum?id=CXjz7p4qha&noteId=4PwoGp1ZDP) to high rates. A simple distinction survives. The **step size** is invariant under rotating a weight vector. Coordinatewise rounding with that step can still change its direction by different amounts. With a unit step, (1, 0) stays fixed while its rotation (0.8, 0.6) rounds to (1, 1). That finite-rate example matters when applying the analysis to few-bit compression.

[9KPJ](https://openreview.net/forum?id=CXjz7p4qha&noteId=iNm1HvfT08) asks how errors accumulate, whether activation quantization works and how large the benefit is. The [reply](https://openreview.net/forum?id=CXjz7p4qha&noteId=5f8S8CwXHj) points to Proposition 1 and the combined activation experiment on 1,000 images (p. 22). An inverse-square scaling under a high-rate noise approximation does not equate weight and output distortions. In Appendix A.6, pp. 18–20, the information lower bound assumes independent layers. One must still show a product reconstruction law preserves the output constraint. Two layers' errors can cancel. Separate layer marginals need not preserve that cancellation.

## A good feasible point can hide a bad search

[N6Nd](https://openreview.net/forum?id=CXjz7p4qha&noteId=qGnYsR2SdN) likes the simple search but requests its actual miss, correct attribution of earlier finite searches, and rates before entropy coding. The [reply](https://openreview.net/forum?id=CXjz7p4qha&noteId=x0DodoymFt) gives 0.00499 for a 0.005 target on a synthetic convolution. That is constraint slack. The relevant optimality gap is the difference in encoded bytes from the cheapest feasible alternative. Figure 4 and Appendix A.8.1 attribute another two to three bits per symbol to coding. The 12.6× versus 12.61× Bayesian search comparison (p. 23) is encouraging on a single 112 KB model.

[4eGc](https://openreview.net/forum?id=CXjz7p4qha&noteId=EGpyguTTRk) asks about executable precision and compact networks. The [response](https://openreview.net/forum?id=CXjz7p4qha&noteId=4cyQYLQtrb) reports MobileNetV2 at 5.33× and 71.19 versus BRECQ at 8× and 71.66 with different references. Decoding into eight-bit weights provides no extra arithmetic speed over ordinary eight-bit inference. The [chair](https://openreview.net/forum?id=CXjz7p4qha&noteId=O485ShdFyi) cites incomplete theory and timing. Retain a promising low-cost storage search, then measure file size with the same coder for alternatives, load latency and peak decoded memory independently.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [qJtZ](https://openreview.net/forum?id=CXjz7p4qha&noteId=fhz0No7vIA) | 70 | substantive | Identifies the asymptotic regime and asks about feasibility of the information bound. Leaves the exact proof defect underspecified. |
| [9KPJ](https://openreview.net/forum?id=CXjz7p4qha&noteId=iNm1HvfT08) | 60 | mixed | Connects layer errors to aggregate behavior. The activation criticism is partly answered by the appendix. |
| [N6Nd](https://openreview.net/forum?id=CXjz7p4qha&noteId=qGnYsR2SdN) | 70 | substantive | Corrects a prior-work attribution and separates the coder from the search. Strong endorsement precedes a direct optimality check. |
| [4eGc](https://openreview.net/forum?id=CXjz7p4qha&noteId=EGpyguTTRk) | 60 | mixed | Asks for a compact architecture with named competitors. Equating impact with mixed-precision arithmetic overlooks storage as a goal. |

<!-- checked pages=1-23 reviews=all discussion=all -->
