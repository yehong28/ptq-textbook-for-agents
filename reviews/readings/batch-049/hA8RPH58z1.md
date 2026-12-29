# CRED — Contrastive Residual Embedding Decoding for Adaptive Concept Unlearning

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 20 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=hA8RPH58z1#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=hA8RPH58z1) · [Chair](https://openreview.net/forum?id=hA8RPH58z1&noteId=hFbKHdrdYy) · [Reject](https://openreview.net/forum?id=hA8RPH58z1&noteId=lHyflIx4ra)

## Ask to see what was actually retrieved

The goal is selective suppression while still answering adjacent questions. Equations 1–7 describe a frozen language model with three prompt conditions. For flagged queries the model contrasts evidence from two knowledge graphs, adds the difference to the original logits and combines outputs from late decoder layers. Equation 2 also includes the frozen model’s answer on the forget side only. The contrast therefore changes more than the source graph. Appendix C reports separately trained RoBERTa classifiers. Training-free describes the language model intervention. Appendix G discloses author LLM assistance for writing, literature discovery, scripts and formatting.

[xmk6](https://openreview.net/forum?id=hA8RPH58z1&noteId=L91AgQnZLZ) asks what the retain side retrieves on a forget query, what happens without it, and what the system stores. In the [worked example](https://openreview.net/forum?id=hA8RPH58z1&noteId=QzL4mtK66v), the authors say the retrieved text omits a specific numerical claim. Their pasted retain snippet explicitly includes that claim. They call the example TOFU, although it describes a news dispute rather than the fictional author profiles of §5.1. The [storage explanation](https://openreview.net/forum?id=hA8RPH58z1&noteId=oWKB135KVg) says only distilled relations remain. Equation 1 includes the supporting text chunk itself. These contradictions call for an inspection of the actual indexed records before inferring any deletion property.

The [relocated ablation](https://openreview.net/forum?id=hA8RPH58z1&noteId=wrHcx8JE7t) in Table 3 is instructive. On TOFU 5% the retain branch raises forget quality from 1.4×10⁻¹¹ to .09, yet forget ROUGE-L stays at .35. Forget quality is a KS test p-value. Ratios of those p-values cannot quantify how much information disappeared. A decisive next test would hold token count and topic fixed while comparing relevant, irrelevant and overlapping retain snippets on queries containing both allowed and restricted attributes. Score specificity of the permitted answer too.

## Separate three kinds of stability

[3Q2i](https://openreview.net/forum?id=hA8RPH58z1&noteId=JSMq5yULyZ) asks why use a graph if the classifier is accurate. The [reply](https://openreview.net/forum?id=hA8RPH58z1&noteId=GWRe9y9RUJ) separates when to intervene from which facts to suppress, and [the reviewer raises to six](https://openreview.net/forum?id=hA8RPH58z1&noteId=FWNI9chuUi). This motivates a source of specific evidence. Whether a graph beats simple retrieval stays open.

[YvrC](https://openreview.net/forum?id=hA8RPH58z1&noteId=f19Pvj5Cyb) obtains [matched ablations](https://openreview.net/forum?id=hA8RPH58z1&noteId=qDr1hA1ewn), [classifier details](https://openreview.net/forum?id=hA8RPH58z1&noteId=qUQtBZD6k6) and [additional backbones](https://openreview.net/forum?id=hA8RPH58z1&noteId=cuUnJGaIHO), then [updates the rating](https://openreview.net/forum?id=hA8RPH58z1&noteId=xF9hWWBbVQ). On Llama-3.3-70B at 1%, Table 11 shows identical .40 forget ROUGE-L for CRED and the retain model, yet a KS p-value of 5.01×10⁻⁷. Stable overlap can coexist with very different distributions.

[5rVk](https://openreview.net/forum?id=hA8RPH58z1&noteId=q45wEwP5KQ) presses on [trigger failures](https://openreview.net/forum?id=hA8RPH58z1&noteId=VbX8rLpwid), [noisy retrieval](https://openreview.net/forum?id=hA8RPH58z1&noteId=l0RazAoxPk), [depth](https://openreview.net/forum?id=hA8RPH58z1&noteId=u2qEy7rJZC), [adaptive strength](https://openreview.net/forum?id=hA8RPH58z1&noteId=nqLnksVJbJ), [leakage and imported baselines](https://openreview.net/forum?id=hA8RPH58z1&noteId=n0oMJZbvBc) and [throughput](https://openreview.net/forum?id=hA8RPH58z1&noteId=0qEeoD5EqO). Changing hop count does not simulate missing facts. The verbatim test has no negatives for estimating false positives. Table 10’s four-bit result keeps verbatim memorization stable while retain knowledge falls from 55 to 48. Report absolute performance, change with precision and distance from retraining separately before summing deviations as in Equation 9.

The [chair](https://openreview.net/forum?id=hA8RPH58z1&noteId=hFbKHdrdYy) still questions novelty over UCD. Both [comparative](https://openreview.net/forum?id=hA8RPH58z1&noteId=8y2bbCjy7X) [replies](https://openreview.net/forum?id=hA8RPH58z1&noteId=dXUJ4h47eb) identify the one-layer ablation as a single-model analogue. It omits the auxiliary models attributed to UCD in §2. It tests depth, leaving the competing system unmeasured.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [YvrC](https://openreview.net/forum?id=hA8RPH58z1&noteId=f19Pvj5Cyb) | 70 | substantive | Identifies a changed ablation backbone, omitted trigger evaluation and two citation errors. Updates without explaining which change mattered. |
| [xmk6](https://openreview.net/forum?id=hA8RPH58z1&noteId=L91AgQnZLZ) | 70 | substantive | Asks to inspect actual retrieved evidence and test the retain branch. The larger claim about data deletion depends on the use case. |
| [5rVk](https://openreview.net/forum?id=hA8RPH58z1&noteId=q45wEwP5KQ) | 60 | substantive | Requests a controlled test with incomplete graphs and costs including retrieval. Initially accepts a broad training-free characterization. |
| [3Q2i](https://openreview.net/forum?id=hA8RPH58z1&noteId=JSMq5yULyZ) | 60 | mixed | Specifies the simpler alternative and confirms a rating change. Accepts the role distinction without a graph-free comparison. |

<!-- checked pages=1-20 reviews=all discussion=all -->
