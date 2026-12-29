# PartInfer: Enabling LLM Inference On Edge Devices
Coverage | Paper: archived extracted text pp. 1–14 of 14 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 6 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=3sbM94O8Ts) · ICLR 2026 · [Rejected](https://openreview.net/forum?id=3sbM94O8Ts&noteId=2u3bK2XjeD)

## Keep the model that earned the speed number

The aim is to fit a dense 3B model on an 8 GB shared-memory Jetson Orin Nano, then make decoding faster. [Sections 2–4, pp. 3–5](https://openreview.net/pdf?id=3sbM94O8Ts#page=3) distinguish neurons routinely active across datasets from those specific to one known task. The profiler sums absolute down-projection input activations, normalizes by token count and merges rankings. Cross-task overlap is described as both 68–72% and 24–26% for top-40% sets. Without an explicit common denominator and the conditioning used to isolate task-specific neurons, these two statistics cannot establish two disjoint functional populations.

[Section 5 and Table 1](https://openreview.net/pdf?id=3sbM94O8Ts#page=5) define three distinct resource choices in the affected layers. Load the 30% task-specific core plus 40% from general rankings. At prefill score all loaded channels, count frequent top activations, then retain the static 30% plus 10% prompt-dependent neurons during decoding. [Appendix A](https://openreview.net/pdf?id=3sbM94O8Ts#page=14) tests a narrow static range (25–35%) and layer choices. Verify layer indexing between its 4–26 and Table 1’s start at 5. No online selection can recover an omitted weight.

Read [Table 2](https://openreview.net/pdf?id=3sbM94O8Ts#page=7), [Table 3](https://openreview.net/pdf?id=3sbM94O8Ts#page=8), [Table 4](https://openreview.net/pdf?id=3sbM94O8Ts#page=9) and [§6.6](https://openreview.net/pdf?id=3sbM94O8Ts#page=10) together for Llama-3.2-3B. The available text incorporates several review-driven additions.

| Method | WMT16 German to English BLEU | SQuADv2 exact match | Peak GB | Decode tokens/s |
|---|---:|---:|---:|---:|
| PartInfer, 70% loaded and 40% computed | 25.68 | 22.55 | 5.97 | 9.85 |
| 70% loaded and all loaded channels computed | 34.91 | 26.41 | — | — |
| bitsandbytes 4-bit | 37.64 | 30.14 | 3.03 | 6.41 |

The introduction’s roughly 11 tokens/s differs from the detailed 9.85. The 13× denominator is disk offload at 0.75. Compared with this 4-bit implementation the speed advantage is about 1.54×, with nearly double the memory and an 11.96 BLEU deficit. Quoting quality from the middle row alongside speed from the first would erase 9.23 BLEU of the actual trade-off.

## What each reviewer recovered

- [8jFi](https://openreview.net/forum?id=3sbM94O8Ts&noteId=pBuv5L8Eg8) requested raw quality, explained ratios, stronger sparse baselines, long-dialogue and MoE evidence. The [reply](https://openreview.net/forum?id=3sbM94O8Ts&noteId=IUxietLrDo) times neuron scoring on an L40S, from 72 ms for 1,000 tokens to 3.01 s for 32,000. This is roughly 42× the time for 32× the input despite the sublinear description. End-to-end Jetson dialogue latency remains unknown.
- [D6c8](https://openreview.net/forum?id=3sbM94O8Ts&noteId=cOjhIyLMeu) pressed for exact FFN implementation, matched speed baselines and separate loading and compute sweeps. The [authors](https://openreview.net/forum?id=3sbM94O8Ts&noteId=FktVYQLvkK) describe ordinary aligned tensor slices across gate, up and down projections. The [global response](https://openreview.net/forum?id=3sbM94O8Ts&noteId=3K2dBB1r9U) adds Qwen and bitsandbytes and cites compatibility difficulties for PowerInfer. The added loading sweep reports 14.87 to 24.70 SQuAD as loading increases from 40% to 80%, trading 9.75 for 8.65 tokens/s. The paper also calls 70% the largest feasible setting. Reconcile memory conditions before interpreting 80%.
- [i3Bv](https://openreview.net/forum?id=3sbM94O8Ts&noteId=3DowtpGHP5) requested server cost, shifted language style, broader tasks and realistic inference stacks. The [reply](https://openreview.net/forum?id=3sbM94O8Ts&noteId=RbsFsoTkK5) gives 22 minutes for Llama-3.2-3B SQuAD profiling. [Table 5](https://openreview.net/pdf?id=3sbM94O8Ts#page=14) reports 5.01 hours and 21.8 GB peak on L40S for 43.7M tokens. Optimized edge runtimes remain untested.
- [7KEv](https://openreview.net/forum?id=3sbM94O8Ts&noteId=FNhPikLavK) found reversed terminology and challenged a theoretical FFN memory delta, inconsistent CoreInfer effects and unseen tasks. The [reply](https://openreview.net/forum?id=3sbM94O8Ts&noteId=YKlOLCqHsZ) fixes labels and suggests prefiltering can occasionally help. Table 4 now reports a 6.88 to 5.97 GB reduction, about 13%. The [shared clarification](https://openreview.net/forum?id=3sbM94O8Ts&noteId=Gy4jukrATi) limits the claim to matched tasks, with no quantified shift tolerance.

The [chair](https://openreview.net/forum?id=3sbM94O8Ts&noteId=4Lmkc9g8hp) asks what speed survives an acceptable loss, including a hybrid with PTQ. On the same device vary resident fraction, computed fraction and precision independently. Measure peak memory, prefill and decoding alongside each task score. Set a quality floor before choosing the fastest feasible system and test a deliberate switch of tasks. [Page 1](https://openreview.net/pdf?id=3sbM94O8Ts#page=1) reports author LLM use for polishing an early draft.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [8jFi](https://openreview.net/forum?id=3sbM94O8Ts&noteId=pBuv5L8Eg8) | 60 | substantive | Separates prefill sorting from decoding speed and raises changing dialogue relevance. No measured failure on long prompts. |
| [D6c8](https://openreview.net/forum?id=3sbM94O8Ts&noteId=cOjhIyLMeu) | 70 | substantive | Identifies the disk denominator and asks which FFN tensors move and how quality changes across both knobs. Suggested alternative engines would still need tuning. |
| [i3Bv](https://openreview.net/forum?id=3sbM94O8Ts&noteId=3DowtpGHP5) | 60 | substantive | Obtains per-task server profiling times and asks for an informal-text holdout. Understates existing nontranslation coverage. |
| [7KEv](https://openreview.net/forum?id=3sbM94O8Ts&noteId=FNhPikLavK) | 70 | substantive | Catches the role reversal, identifies the XSum exception and distinguishes omitted weights from peak memory. The exception’s mechanism remains conjectural. |

<!-- checked pages=1-14 reviews=all discussion=all -->
