# Distill Globally, Train Locally: Error-Localized Recovery for 4-bit LLMs
Coverage | Paper: archived extracted text pp. 1–19 of 19 including appendices. Figure images and separate revisions excluded | Reviews: 5/5 | Discussion: all archived notes including 5 author responses, 4 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=uG51pMvR1g) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=uG51pMvR1g&noteId=NaerDlxItY)

## What is localized

LoDiQ restricts the trainable weights while gradients still traverse the entire network. [Equations 2–4](https://openreview.net/pdf?id=uG51pMvR1g#page=4) sort activations by maximum magnitude, rank each channel by activation quantization residual energy times squared quantized weight-column norm and move the top 128 to a trainable tail. This is the squared Frobenius norm of one channel's contribution to the output error. Summing such scores omits interactions between channels. Moving them also changes which neighbors share a scale. The score is measured before that regrouping.

[Sections 3.2–3.3](https://openreview.net/pdf?id=uG51pMvR1g#page=5) add a second, separately trainable set of columns fed by the quantized activation residual. Lite skips this expansion, Max uses it everywhere and Pro allocates half the extra parameter budget. Pro uses a knapsack scored by the reduction in squared output errors weighted by NLL gradients, subtracting one standard error across sequences. The final KL uses 16 teacher tokens **and a seventeenth cell** for all remaining mass. [Appendix A.3](https://openreview.net/pdf?id=uG51pMvR1g#page=14) gives 0.9616 mean gradient cosine against full KL on the tested Qwen3-8B setup. The extra columns share one expanded low-bit matrix multiplication at inference.

[Table 5](https://openreview.net/pdf?id=uG51pMvR1g#page=8) gives the essential scale comparison. Qwen3-8B MXFP4 zero-shot starts at 65.93, reaches 66.26 with untrained Lite and 67.19 with untrained Max. Distilling Max raises it to 69.75. Trained Pro gets 69.94. The largest gain in this sequence comes from teacher supervision. [Tables 9–10](https://openreview.net/pdf?id=uG51pMvR1g#page=16) temper near-dense claims. Llama-3-8B NVFP4 Max barely exceeds ARCQuant, 72.36 against 72.33, and still trails BF16 MMLU 62.58 to 65.48.

## What each reviewer tried to isolate

- [NyUU](https://openreview.net/forum?id=uG51pMvR1g&noteId=UGBT8fFGYY) asked for parameter-efficient distillation, alternatives to the score and a reason to allocate with NLL. The [reply](https://openreview.net/forum?id=uG51pMvR1g&noteId=P5GaxReqS4) adds FP4 QLoRA and EfficientQAT. Retained QLoRA gets better Qwen3-8B MXFP4 perplexity, 9.460 versus 9.730, but lower zero-shot 69.29 versus 69.75. The baselines use next-token NLL. The [reviewer](https://openreview.net/forum?id=uG51pMvR1g&noteId=At7TjV376Z) therefore kept the rating and still wanted gradient-based channel selection. NLL versus KL for layer allocation also switches between a BF16 and quantized reference forward, so those results confound objective and model state.
- [LBZF](https://openreview.net/forum?id=uG51pMvR1g&noteId=5GZndT6JPl) requested actual preparation and training cost, native accuracy verification, uncertainty and a test that the proxy predicts gains. The [reply](https://openreview.net/forum?id=uG51pMvR1g&noteId=ZHyk4dm1iL) distinguishes H20 fake quantization in training from packed RTX 5090 evaluation and supplies timing. It does not show paired fidelity across the entire suite or calibration of the proxy's numerical predictions.
- [eaNc](https://openreview.net/forum?id=uG51pMvR1g&noteId=jq4ig3vx4d) wanted the same accuracy and cost experiment for full QAD. The [reply](https://openreview.net/forum?id=uG51pMvR1g&noteId=dfPge3Id7v) extends the original [Table 7](https://openreview.net/pdf?id=uG51pMvR1g#page=9) 100M-token comparator to 800M on AceReason-7B. Full QAD consumes 495.13 H20 GPU-hours versus 1.03 for 1M-token LoDiQ, scoring 61.89/66.67 versus 62.33/67.67 on AIME25/26. These are measured operating points with different data budgets. The [follow-up](https://openreview.net/forum?id=uG51pMvR1g&noteId=ZV3NNigXDc) credits the comparison while retaining the simpler matched-distillation challenge.
- [8J68](https://openreview.net/forum?id=uG51pMvR1g&noteId=JPPvE5cS4Z) raised OWQ, PEFT, activation storage, cost and small AIME differences. The archived [reply marked part 2/2](https://openreview.net/forum?id=uG51pMvR1g&noteId=jKLEh0aPQ3) explains 30 sampling rounds over the same questions. Repetition reduces decoding noise while uncertainty over questions remains. [The reviewer](https://openreview.net/forum?id=uG51pMvR1g&noteId=7iy6GgtPdp) judged the improvements over amax and adapted OWQ modest and noted mixed precision can also be efficient. The archive lacks part one, so an OWQ figure cannot be recovered here.
- [7WrV](https://openreview.net/forum?id=uG51pMvR1g&noteId=FVaZzQcFgr) asked about the source token budget, random selection and perplexity below BF16. The [authors](https://openreview.net/forum?id=uG51pMvR1g&noteId=kOUt6JTJsr) confirm identical WikiText-2 scoring and distinguish a corpus-specific improvement from general superiority. Qwen3-8B random, amax and error-localized training give 67.94, 69.37 and 69.75, but amax beats the proposed rule on perplexity. Llama gains a full accuracy point over amax. [7WrV](https://openreview.net/forum?id=uG51pMvR1g&noteId=CiwsGdqtef) still questioned the mechanism.

The [chair](https://openreview.net/forum?id=uG51pMvR1g&noteId=ZEt02sJpln) credits practical recovery and cites modest, mixed incremental gains in rejecting the paper.

## Two changes to the lesson

Count preparation. Combining the timing reply with [Table 3](https://openreview.net/pdf?id=uG51pMvR1g#page=8), Qwen3-32B Pro takes about 4.94 H20 hours including scoring and preprocessing, versus 4.78 for Max. Pro saves peak memory, 81.32 versus 85.69, while costing slightly more time on this accounting. The 32B full-QAD memory figure remains analytical.

Then freeze the actual microscaling groups. Compare random, amax, gradient and proposed training masks at that fixed layout using the identical compact teacher, optimizer steps and trainable width. Repeat with each mask's preferred reorder. The difference between the two experiments would identify how much localization comes from changing quantization neighborhoods.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [NyUU](https://openreview.net/forum?id=uG51pMvR1g&noteId=UGBT8fFGYY) | 70 | substantive | Returns to fairness of parameter-efficient controls and asks what connects NLL to allocation after the reply. |
| [LBZF](https://openreview.net/forum?id=uG51pMvR1g&noteId=5GZndT6JPl) | 60 | substantive | Requests a direct proxy test, native accuracy and preparation cost. No independent deployment check. |
| [eaNc](https://openreview.net/forum?id=uG51pMvR1g&noteId=jq4ig3vx4d) | 70 | substantive | Asks for full distillation on equal terms and reconsiders the longer training comparison in the response. |
| [8J68](https://openreview.net/forum?id=uG51pMvR1g&noteId=JPPvE5cS4Z) | 60 | substantive | Distinguishes small AIME changes from cost and storage. The partial archived reply limits assessment of the full exchange. |
| [7WrV](https://openreview.net/forum?id=uG51pMvR1g&noteId=FVaZzQcFgr) | 60 | substantive | Checks why perplexity can improve over BF16 and asks about random selection. The follow-up is less specific. |

<!-- checked pages=1-19 reviews=all discussion=all -->
