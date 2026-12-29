# KVarN — Variance-Normalized KV-Cache Quantization for Improved Reasoning in LLMs

Coverage | Paper: pp. 1–22, all extracted text including references and appendices | Reviews: 4/4 | Discussion: 11/11 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · lOAjZwcSJk](https://openreview.net/pdf?id=lOAjZwcSJk) · [Reject](https://openreview.net/forum?id=lOAjZwcSJk&noteId=GFXqssK9cR)

## What happens after a cache error?

If an already compressed prefix changes the hidden states that produce the next keys, then quantizing a clean full sequence in one shot suppresses part of the treatment. [§§3.1–3.3, pp. 3–5](https://openreview.net/pdf?id=lOAjZwcSJk#page=3) repeat the *same tokens* in blocks while carrying compressed cache forward. This separates hidden-state feedback from changes in generated words. It complements the [restoration and injection tests in Fig. 1](https://openreview.net/pdf?id=lOAjZwcSJk#page=2). Replacing just the worst 5% of errors helps output KL disproportionately to their minority share of MSE [Fig. 13](https://openreview.net/pdf?id=lOAjZwcSJk#page=16). A perturbation parallel to a key scales its logit, whereas damage from an orthogonal residual depends on the query. Greater damage at equal energy here is empirical, under one model and quantizer [Appendix I](https://openreview.net/pdf?id=lOAjZwcSJk#page=18).

KVarN rotates channels and alternately rescales rows and columns of cache tiles before linear rounding [Algorithm 1](https://openreview.net/pdf?id=lOAjZwcSJk#page=21). [Figs. 10–12](https://openreview.net/pdf?id=lOAjZwcSJk#page=15) separate initial fidelity and long-horizon stability. Their combination helps at two bits. Hadamard alone accounts for much more of the FP8 result. [Tables 1–3](https://openreview.net/pdf?id=lOAjZwcSJk#page=7) also depend on model. On MATH500 the gain over KIVI is 1.4 points on Qwen3-4B and 10.4 on the Phi reasoning model. The [serving test](https://openreview.net/pdf?id=lOAjZwcSJk#page=22) fixes a 12K context and just 512 new tokens.

## Which measurements changed the case?

- [BS6L](https://openreview.net/forum?id=lOAjZwcSJk&noteId=nN9WvR32hT) credited the restoration test and fast kernel but questioned novelty over QuaRot, SINQ, KVLinC and NSNQuant. Why rotate for short benchmarks if the long-horizon advantage appears much later? The [reply](https://openreview.net/forum?id=lOAjZwcSJk&noteId=5aZ8UGx9lI) reports losses without rotation on AIME and MATH, small MAE variation over pseudo-decode blocks 128–512 and growing advantage over KIVI at larger groups. Adding KVarN to KVLinC improves strict IFEval from 78.56 to 79.67. This tests complementarity. A fixed-budget contest and a direct same-rounding iteration sweep remain open.
- [E6a1](https://openreview.net/forum?id=lOAjZwcSJk&noteId=ezbKQT4RnC) pressed on unequal budgets, missing matched kernels and long generations. The [authors](https://openreview.net/forum?id=lOAjZwcSJk&noteId=qejFtvM444) clarify that 2.25 bits applies to the body. Including 256 protected tokens raises average precision to 5.69 bits at 1,024 tokens. At 8K input and 8K output, eight concurrent requests use 4.69 versus 20.02 GiB allocated KV memory and 36.88 versus 50.33 GiB peak GPU memory. Neither ratio is the asymptotic compression factor. TurboQuant's protected layers also survive a nominal 3-bit match.
- [aCSR](https://openreview.net/forum?id=lOAjZwcSJk&noteId=jo3axXygIL) asked about absolute latency, batch scaling, QA and agents. [New data](https://openreview.net/forum?id=lOAjZwcSJk&noteId=LkeAWuvKKX) show a TriviaQA exact-match loss against FP16 and lower fixed-length throughput than simpler 2-bit variants of the authors’ kernel. The [reviewer](https://openreview.net/forum?id=lOAjZwcSJk&noteId=UYiMOimnXe) wanted repeated comparisons and trajectory controls. In [ten repeats](https://openreview.net/forum?id=lOAjZwcSJk&noteId=hGFRoCkGpe) KVarN trails KIVI-style throughput by 2.4% at concurrency one and essentially ties at eight, with slower first token. Three retail-agent runs give similar completion to FP16 within uncertainty, yet tool errors rise from 12.0% to 15.6% and interaction time from 160.1 to 174.9 seconds. Agreement between repeated FP16 trajectories remains unknown. [Asked about concurrent accuracy](https://openreview.net/forum?id=lOAjZwcSJk&noteId=L3svD7GPo9), the [authors](https://openreview.net/forum?id=lOAjZwcSJk&noteId=TU5uIa9PCe) explain tile independence and batched evaluation. This supports absence of cross-request statistics. The requested quality sweep is still missing.
- [x5af](https://openreview.net/forum?id=lOAjZwcSJk&noteId=DryZOW5BNC) also questioned the evaluation stack, memory, uncertainty, omitted accumulation precedents, component and parameter sensitivity and presentation. The [reply](https://openreview.net/forum?id=lOAjZwcSJk&noteId=AUUD34tpzt) clarifies KVQuant settings, acknowledges PM-KVQ and GEAR and adds NSNQuant. Its Phi MATH score trails by 8.3 points, while Qwen AIME ties. [Most concerns cleared](https://openreview.net/forum?id=lOAjZwcSJk&noteId=ySAwfJ3RZE) except novelty. The [final defense](https://openreview.net/forum?id=lOAjZwcSJk&noteId=avbp2Abd1x) offers superadditive AIME gains and quality without a codebook. The specific role of iteration remains underdetermined by kurtosis [Table 4](https://openreview.net/pdf?id=lOAjZwcSJk#page=17) and system comparisons that change both normalization and decoder.

The [chair](https://openreview.net/forum?id=lOAjZwcSJk&noteId=1bPRToLv01) found limited advance and uncertain value per throughput sacrificed. The rebuttal's expanded table numbers differ from this archived PDF.

## Keep the feedback loop in the benchmark

Use fixed tokens to isolate internal feedback, fixed output lengths to price a kernel, then free stopping to price successful work. An agent can rescue final success by taking extra actions. Compare time and errors per assigned task, paired success and retry counts against repeated full-precision baselines before inferring that a faster kernel makes an application faster.

Additional thread records · [Authors 9](https://openreview.net/forum?id=lOAjZwcSJk&noteId=PO7JzCaHzJ)

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [BS6L](https://openreview.net/forum?id=lOAjZwcSJk&noteId=nN9WvR32hT) | 60 | substantive | Compares specific existing transforms and asks why the additional step is needed on short tasks. |
| [E6a1](https://openreview.net/forum?id=lOAjZwcSJk&noteId=ezbKQT4RnC) | 70 | substantive | Challenges the denominator for protected tokens and unmatched kernels and relates these to long continuations. |
| [aCSR](https://openreview.net/forum?id=lOAjZwcSJk&noteId=jo3axXygIL) | 70 | substantive | Requests absolute latency and actual task performance together, then returns to interpret new scaling evidence. |
| [x5af](https://openreview.net/forum?id=lOAjZwcSJk&noteId=DryZOW5BNC) | 60 | mixed | Distinguishes an effective recipe from novelty over accumulation precedents. Several other requests are generic. |

<!-- checked pages=1-22 reviews=all discussion=all -->
