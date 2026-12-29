# Same Recipe, Different Weights: Quantization and Decision Stability Across Backends
Coverage | Paper: archived extracted text pp. 1–16 of 16 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=SB0L6kLa11) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=SB0L6kLa11&noteId=Rz3N1DrxSR)

## A causal control was already in the paper

The authors ask whether applying one Keras 3 weight-only recipe in PyTorch, JAX and TensorFlow yields the same state, decisions and cost. [Sections 3–4](https://openreview.net/pdf?id=SB0L6kLa11#page=2) and [Appendix A.4](https://openreview.net/pdf?id=SB0L6kLa11#page=13) specify symmetric per-output INT8 and packed INT4 with groups dividing the contracting dimension up to 32. Even INT4 retains per-row INT8 embeddings and some FP32 layers. The 30 FP32 model-pair manifests all match. All 60 independently quantized comparisons contain some mismatch. A single CLIP weight probe on PyTorch versus JAX is more informative than this striking tally. The scales agree and just 37 of 589,824 unpacked INT4 entries differ, each by one level ([p. 7](https://openreview.net/pdf?id=SB0L6kLa11#page=7)).

The key intervention overwrites every target variable with the PyTorch state and verifies exact identity. In [§5.4](https://openreview.net/pdf?id=SB0L6kLa11#page=6) the eight ViT and CLIP transfers preserve all 800 held-out choices, with small residual arithmetic differences. Relative to independent target construction, CLIP INT4 changes one decision per target in the full 1,000. Given the identical holdout decisions before and after, the changed example must lie in calibration. A changed packed state can therefore affect a decision even in the image experiment.

[Tables 3 and 4](https://openreview.net/pdf?id=SB0L6kLa11#page=6) explain why practitioners need separate tests. The three backends agree on every held-out image for every tested image recipe. Yet ViT INT8 retains only 781/800 of its own FP32 decisions at worst, after passing the 99% calibration rule at 199/200. For Qwen2.5 INT4 the worst cross-backend continuation agreement is 8/8 and worst FP32 retention is 0/8. For Qwen3 and Gemma3 INT4 the former falls to 5/8. These are exact continuation counts over 16 greedy steps, with no quality judgment. The observed margin condition certifies agreement only when the reference lead exceeds twice the largest logit perturbation. Failure is inconclusive. Only common-prefix steps represent matched inputs.

## The reviews converge on one missing experiment

- [tqk4](https://openreview.net/forum?id=SB0L6kLa11&noteId=64a8TlDoGl) values the causal decomposition but asks to transplant into a decoder or VLM where decisions actually diverge. Report code-level disagreement throughout the network, including counts and magnitudes, then repeat on more prompts or images. The single CLIP probe cannot characterize the mismatched tensors in generation.
- [2a6U](https://openreview.net/forum?id=SB0L6kLa11&noteId=FGbq7fTwu0) asks which numerical operation first creates the discrepancies. With scales identical, compare the normalized weights around half-integers and isolate division and rounding. The reviewer also questions the tiny selection and generation samples, weak INT4 retention under this simple recipe, and direct-eager timing. [Appendix A.1](https://openreview.net/pdf?id=SB0L6kLa11#page=11) confirms nonuniform gradient tracking and five samples per worker. Inference mode throughout and independent process repeats are needed. Relevance to optimized quantizers remains open.
- [6EdS](https://openreview.net/forum?id=SB0L6kLa11&noteId=XASLThR4Q2) situates cross-framework disagreement against CRADLE and wants a new diagnosis with deployment consequences. Test BF16/FP16, native stacks, in-distribution ImageNet margins, larger generation samples, selection uncertainty and hardware-specific sources of slowdown. The manuscript already limits the 1.82–4.61× median INT4 latency ratios to eager dequantization on an A100 ([Table 2](https://openreview.net/pdf?id=SB0L6kLa11#page=5)). That qualification still leaves the source of the overhead unresolved.

No author response is archived. [The chair](https://openreview.net/forum?id=SB0L6kLa11&noteId=NPLo8l87m3) credits the separation between state and decisions while identifying the absent generation intervention as central.

## Stronger next study

Freeze each prompt at the first differing token. Cross each backend's saved state with every execution backend. If the winner follows the state, swap suspect blocks and separately replace scales and integer codes. If it follows execution, instrument the fixed-state forward pass. If both matter, report that interaction explicitly. Then replay the interventions on held-out prompts with validation-selected thresholds.

For scale, my approximate single-proportion 95% Wilson intervals on the ViT counts are 97.22–99.91% and 96.32–98.47%. Those illustrations ignore selection over recipes, minima over comparisons and class stratification. The missed empirical target is precise. A general claim of selection failure needs repeated stratified splits that rerun the selector each time.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [tqk4](https://openreview.net/forum?id=SB0L6kLa11&noteId=64a8TlDoGl) | 60 | substantive | Asks whether code differences survive to changed outputs in a decoder or vision-language model. No transplant run supplied. |
| [2a6U](https://openreview.net/forum?id=SB0L6kLa11&noteId=FGbq7fTwu0) | 70 | substantive | Follows equal scales to half-integer boundaries to identify the first operation producing a disagreement. |
| [6EdS](https://openreview.net/forum?id=SB0L6kLa11&noteId=XASLThR4Q2) | 60 | substantive | Identifies prior framework comparison work and asks for consequential native-stack failures. Evidence is largely prospective. |

<!-- checked pages=1-16 reviews=all discussion=all -->
