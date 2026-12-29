# The Super Weight in Large Language Models

Coverage | Paper: pp. 1–15 of 15 in the archived text extraction, including references and supplementary material. Figure images omitted. The extraction flattens equations and table columns | Reviews: 5/5 | Discussion: all 7 author replies and 6 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=0Ag8FQ5Rr3#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=0Ag8FQ5Rr3) · [Chair](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=9tCo14UeDJ) · [Reject](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=FoD8UGTqVA)

## A discovery and three distinct interventions

The paper asks whether most of the damage from losing outlying parameters can concentrate in a single scalar. Section 3.1, pp. 3–4, locates a candidate by matching jumps in the input and output of an MLP projection. It uses one prompt, and repeats detection after removing candidates when several may exist. That last step limits the single-pass claim for exhaustive discovery.

Table 1 on p. 3 separates dependence from mediation. Llama-7B WikiText-2 perplexity starts at 5.67, rises to 1,211.11 after deleting the candidate and reaches 6.08 after deleting 7,000 other large weights instead. Restoring the associated activation while leaving the weight absent only brings perplexity to 720.57. The restored accuracy is printed as 50.09 in Table 1 and 49.94 in §3.2 on p. 5. Both support partial recovery. Appendix A.5 on p. 14 reports that attention sinks persist after deletion, so the mere presence of a sink is insufficient for preserving quality.

The compression experiments ask a different question. Sections 4–5 on pp. 6–9 simulate activation quantization by replacing one value before rounding and restoring it afterward. Weight quantization combines clipping and restoration. The latter tunes a threshold on 500 training examples, so the entire weight experiment cannot be described as free of calibration data. Table 5 on p. 13 selects amplification by best average accuracy, limiting what its small gains say about unseen tasks.

## Which objections survived?

- [zzW7](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=92gomx5hZI) recognized earlier activation work and existing protection in AWQ and SqueezeLLM. The [authors distinguished](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=uHdCMWs7SL) seeing an activation from identifying a cause. Their stopword argument was task-dependent and their weight-decay explanation for optimal scaling was conjectural. The [reviewer raised the rating to 6](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=dDsJqGz5Ha) for the scientific insight.
- [agim](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=AHFqm7sJ6A) wanted the training origin, generality beyond LLMs and larger practical gains. The [authors](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=JzUJFMWGqZ) described initial growth then decline in an OLMo-1B trace. They did not isolate weight decay or compare training recipes. The [reviewer held](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=6KOIJUTr1h).
- [rhtc](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=1NQzkdoaFW) challenged the distinction from a high threshold, candidate selection, comparison sets, restoration protocol, figures and inconsistent terminology. The [response](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=UVhEzsa98s) clarified that candidates need not be the largest and described the pathway. The [follow-up](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=q2e8i1ckuE) and [later comment](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=6L0xIEMYoN) maintained that the selection protocol was still underspecified.
- [72Gg](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=4D9YNT9eYK) asked about median cost, stronger SmoothQuant controls and actual throughput and memory. The [reply](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=A8a9HiVBwF) suggested a constant-time placeholder and deferred further comparisons. The [reviewer](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=sYtgi5cyQL) still required a performance gain. The [authors defended](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=dzBEmmCLFK) discovery as a contribution in its own right.
- [DNuv](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=9upDATEe8Z) asked about sensitivity to inputs, magnitude controls limited to the identified layer, clipping and activation restoration. The [reply](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=LHSa5MZbgL) distinguished weight and activation experiments and training from test data. Its last paragraph describes removing both quantities, contrary to §3.2 and Table 1. The [reviewer accepted the clarification](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=svgNXMGCm1) and raised their assessment but still requested the same-layer and clipped weight baselines.

## What transfers

The chair credited resolution of the originality objection but saw remaining gaps in explanation and utility. Before using deletion sensitivity to allocate higher precision, hold clipping fixed and measure the effect of restoring the actual rounded value to full precision. Compare with an equal number of same-layer candidates chosen by magnitude. That separates the value of discovering a dependency from the gain available under the intended intervention.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [zzW7](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=92gomx5hZI) | 60 | substantive | Locates prior protection mechanisms and asks what remains beyond recognizing extreme activations. No independent test is visible. |
| [agim](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=AHFqm7sJ6A) | 50 | mixed | Training origin matters, though requests for more domains and larger gains do not isolate a mechanism. |
| [rhtc](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=1NQzkdoaFW) | 60 | mixed | Questions how a cutoff selects the candidate and how the restoration was done. Some points concern terminology alone. |
| [72Gg](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=4D9YNT9eYK) | 60 | substantive | Connects the median operation to measured throughput and asks for a stronger smoothing comparison. The answer remains largely prospective. |
| [DNuv](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=9upDATEe8Z) | 70 | substantive | Identifies within-layer magnitude controls and separates activation restoration from weight protection. The proposal is checkable. |

<!-- checked pages=1-15 reviews=all discussion=all -->
