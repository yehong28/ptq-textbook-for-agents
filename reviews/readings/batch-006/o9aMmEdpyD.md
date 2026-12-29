# Error-Guided Refinement and Composition for LLM Quantization

Coverage | Paper: pp. 1–20, all extracted text including references and appendices A–D | Reviews: 3/3 | Discussion: 14/14 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · o9aMmEdpyD](https://openreview.net/pdf?id=o9aMmEdpyD) · [Reject](https://openreview.net/forum?id=o9aMmEdpyD&noteId=ZlMqEtCkl2)

## Which step buys the improvement?

The authors ask whether the weights that different quantizers preserve best can be combined without a per-weight selector. [Figure 1 and Table 1](https://openreview.net/pdf?id=o9aMmEdpyD#page=4) establish a starting point. On one query matrix AWQ is closer on 50.77% of weights and GPTQ on 36.87%. Taking the closer value lowers perplexity in all 16 reported conditions, but [Appendix B](https://openreview.net/pdf?id=o9aMmEdpyD#page=16) charges 1.25 extra bits per weight for a mask and second parameter set. The construction enforces an elementwise advantage. Model-level improvement is empirical.

[Equation 1](https://openreview.net/pdf?id=o9aMmEdpyD#page=5) refits the original weights with a scalar codebook per 2,048 weights and a scale per 128. Source accuracy modulates the empirical Fisher weights by a bounded factor between 1.5 and 2 at the chosen setting. [Section 5](https://openreview.net/pdf?id=o9aMmEdpyD#page=6) then prunes two converted codebooks to one, initializes common scales by geometric means and refines with Fisher weights alone. [Appendix C](https://openreview.net/pdf?id=o9aMmEdpyD#page=18) alternates assignments, centers and scales. The final representation costs 3.1875 or 4.25 bits per weight under [Table 9’s assumptions](https://openreview.net/pdf?id=o9aMmEdpyD#page=17). Composition adds no labels. Baseline storage assumes FP16 zero points.

[Tables 2–4](https://openreview.net/pdf?id=o9aMmEdpyD#page=8) permit two readings. The composition beats both uniform sources in 20/20 conditions and the better conversion in 17/20. On three-bit Qwen3 WikiText-2, however, most of the 8.359 to 7.860 improvement is already present at 7.865 after GPTQ conversion. Fisher-only conversion reaches 7.905. On OPT the composition loses to one conversion on WikiText-2 and wins on [C4](https://openreview.net/pdf?id=o9aMmEdpyD#page=20). The seven-task averages compare composition to original quantizers.

## The same controls moved votes in opposite directions

* [n6fH](https://openreview.net/forum?id=o9aMmEdpyD&noteId=bZjNywzfAW) suspected the real improvement came from Fisher-weighted nonuniform clustering plus scales. [New controls](https://openreview.net/forum?id=o9aMmEdpyD&noteId=tBZHzh87p6) report a composition win over Fisher-only conversion in 19/20 conditions. Three independent Fisher-only k-means++ starts with 60 updates each lose on all 12 final Fisher objectives and 23/24 perplexity comparisons. This tests longer optimization and initialization variability on the control side. [Sequential AWQ then GPTQ and storage-matched SqueezeLLM](https://openreview.net/forum?id=o9aMmEdpyD&noteId=02BUUWmuze) lose in 4/4 and 7/8 WikiText cases. The latter uses a sparse branch, leaving the requested dense comparison open. [The reviewer raised weak reject to weak accept](https://openreview.net/forum?id=o9aMmEdpyD&noteId=K2W61jJHeF), retaining novelty and efficiency reservations. [Kernel measurements](https://openreview.net/forum?id=o9aMmEdpyD&noteId=5Hd7FnT0Jm) and [preparation costs](https://openreview.net/forum?id=o9aMmEdpyD&noteId=amgoxrBTu8) followed.
* [5u3P](https://openreview.net/forum?id=o9aMmEdpyD&noteId=lrzDz09DoW) asked whether switching objectives and adding iterations explains the improvement. [An extra Fisher-only refinement of each converted source](https://openreview.net/forum?id=o9aMmEdpyD&noteId=0lLWnAAVGD) with the same 30-iteration cap leaves the composition ahead in seven of eight cases. A [matched SqueezeLLM comparison](https://openreview.net/forum?id=o9aMmEdpyD&noteId=xP4FcBhpiW) complements this result. The [downstream reply](https://openreview.net/forum?id=o9aMmEdpyD&noteId=aokFQgnnf4) uses a new three-source variant that adds the Fisher-only source and changes deletion scoring and update order. Its four wins over the best individual endpoint on five models cannot identify the original two-source effect. No reviewer reply follows the [request for reconsideration](https://openreview.net/forum?id=o9aMmEdpyD&noteId=Xe7QSDo2yu) or [timings](https://openreview.net/forum?id=o9aMmEdpyD&noteId=2OAmPafQr1).
* [sS2w](https://openreview.net/forum?id=o9aMmEdpyD&noteId=hXsxjETEbH) asked about recent baselines, small gains, latency and the mismatch with GPTQ’s activation-dependent objective. [The authors](https://openreview.net/forum?id=o9aMmEdpyD&noteId=MZAkQR6I6e) point to Qwen3 and direct selection results. [Packed inference](https://openreview.net/forum?id=o9aMmEdpyD&noteId=iTYYx6j7jg) beats the tested sparse SqueezeLLM implementation at batch one. [Offline costs](https://openreview.net/forum?id=o9aMmEdpyD&noteId=rNwWda0Vk9) include 61.26 minutes for Fisher and 158.15 CPU wall-clock minutes across conversions and composition, excluding source generation and packing. [The reviewer lowered weak reject to reject](https://openreview.net/forum?id=o9aMmEdpyD&noteId=MX5J8qmsG3), seeking variance estimates and direct comparisons against AWQ, GPTQ, conversion alone and stronger quantizers.

## What the chair still needed

The [chair](https://openreview.net/forum?id=o9aMmEdpyD&noteId=sgfuqvHQGX) records three initial weak rejects. The final scores split 1, 2 and 3. The crucial missing estimate is the paired distribution of the small composition increment. Repeat both branches over identical calibration draws, time them through packing, and include two Fisher-only restarts fed through exactly the same pruning and refinement. If this control ties the two-source version, the representation and multi-start procedure may still be useful. Distinct source errors would lose their claim to explain the gain.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [sS2w](https://openreview.net/forum?id=o9aMmEdpyD&noteId=hXsxjETEbH) | 70 | substantive | Questions the mismatch with GPTQ's objective and revisits whether the measured improvement is meaningful after discussion. |
| [n6fH](https://openreview.net/forum?id=o9aMmEdpyD&noteId=bZjNywzfAW) | 70 | substantive | Poses Fisher-weighted clustering with scales as the rival and revises the judgment after new controls while retaining efficiency concerns. |
| [5u3P](https://openreview.net/forum?id=o9aMmEdpyD&noteId=lrzDz09DoW) | 70 | substantive | Separates extra refinement time from objective choice and elicits a matched Fisher-only continuation. |

<!-- checked pages=1-20 reviews=all discussion=all -->
