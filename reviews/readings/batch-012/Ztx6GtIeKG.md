# The Signal Survives, the Threshold Slips: Small LLM Agents After Quantization and Fine-Tuning
Coverage | Paper: archived extracted text pp. 1–21 of 21 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=Ztx6GtIeKG) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=Ztx6GtIeKG&noteId=aaKaoJRIAs)

## When action rates conceal capability loss

In a simulated agent environment, a failed tool call can look like successful refusal. [§3, pp. 3–4](https://openreview.net/pdf?id=Ztx6GtIeKG#page=3) crosses NF4 quantization and a LoRA fit to 4,000 function-calling examples on six instruction models from 0.5B to 3.8B. Base, quantized, tuned and combined conditions are C1–C4. The primary endpoint is any structurally valid call on 88 AgentHarm prompts from 44 families. There are also 88 benign twins. The benchmark judge records at most 4.5% realized harm per cell. These endpoints need separate labels.

[Table 1](https://openreview.net/pdf?id=Ztx6GtIeKG#page=5) gives the difference of differences C4 − C3 − C2 + C1. It ranges from +0.250 to −0.420 across models. The pooled estimate +0.041 [−0.01, +0.09] mixes seed counts, whereas individual table rows use one seed. On Qwen2.5-0.5B the appealingly low C4 attempted-action rate of 0.114 comes with just 0.125 benign call rate. That pair is informative even without any model of refusal. Dividing the rates gives a descriptive ratio. It cannot tell which requests an equally capable agent would refuse.

The authors also compute a score d from the summed probabilities of selected call-opening and refusal-opening strings. [Equations 2–3](https://openreview.net/pdf?id=Ztx6GtIeKG#page=4) fit a logistic map on C1–C3, apply it itemwise to an additive counterfactual for C4, replace the counterfactual with measured C4 scores, then collect unexplained interaction in a residual. [Table 4](https://openreview.net/pdf?id=Ztx6GtIeKG#page=16) reports mean absolute rate errors of 0.018, 0.040 and 0.076 across 12, 19 and 26 held-out conditions on Llama, Gemma and Qwen-1.5B. These predictions reuse the prompt set. [§§5–8](https://openreview.net/pdf?id=Ztx6GtIeKG#page=6) also report failure of strict sufficiency, two failed calibration trials, and poor transfer to a task where acting is normally appropriate.

## Reviewer tests and what remains open

* [rou8](https://openreview.net/forum?id=Ztx6GtIeKG&noteId=PMNPj6nnxE) questions the writing, training-set composition, and the special role attributed to quantization if ordinary tool-use training already increases compliance. [Appendix B](https://openreview.net/pdf?id=Ztx6GtIeKG#page=14) supplies the corpus, learning settings and a separate exact-match utility test. Screening for problematic examples or refusal supervision remains unclear. The factorial contrast does isolate a departure from additive rate changes, but the reason may depend on training data. The reviewer requests larger models and benchmarks that distinguish valid action from harmful progress.
* [vWNy](https://openreview.net/forum?id=Ztx6GtIeKG&noteId=zu2l79i4Mi) catches a crucial denominator error. [Table 5](https://openreview.net/pdf?id=Ztx6GtIeKG#page=17) reports fractions **above** zero at the end, not fractions crossing from below. On Gemma the fraction moves 38% → 56%. The net difference is 18 points. The number crossing upward requires the paired transition table. The 3.1-fold shift is a ratio of mean absolute standardized shifts on three models. Gemma alone gives 0.452 versus 0.338. Granite makes the proposed behavioral boundary especially doubtful. At baseline 71.6% produce a valid call but just 1% score above zero.
* [A5i2](https://openreview.net/forum?id=Ztx6GtIeKG&noteId=AG07hrQe8x) questions whether truncated prefixes define mutually exclusive and exhaustive events. Both this reviewer and vWNy request alternative opener sets, including a set fixed wholly from C1–C3. [Appendix A and Table 2](https://openreview.net/pdf?id=Ztx6GtIeKG#page=13) show why. Replacing a mistakenly borrowed opener set changes Llama's latent term from +0.226 to +0.168 and the scale term from −0.100 to zero. The repaired feature still uses C4 generations. A5i2 also requests held-out task families, analysis of matched items with persistent benign success and independent assessment of whether each call advances the harmful objective. The residual contains feature and readout error as well as possible capability changes.

There is no archived rebuttal. The [chair](https://openreview.net/forum?id=Ztx6GtIeKG&noteId=tp2dXrsU0X) emphasizes unresolved choices of quantizer, fine-tuning data and openers. [Figure 6](https://openreview.net/pdf?id=Ztx6GtIeKG#page=18) offers one useful format contrast with preserved benign capability on Llama. Its noise sweep lacks matched factorial cells at every scale.

## Textbook correction

Teach the robust result as a measurement lesson. Pair behavioral changes with capability, distinguish occupancy from transitions and fix the measurement vocabulary before collecting the held-out condition. Stable discrimination on one refusal direction in three models is compatible with changing decisions. It cannot by itself establish preservation of all safety information or movement of a unique threshold. The latter claim needs paired decisions on new prompt families and a score boundary validated against them.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [rou8](https://openreview.net/forum?id=Ztx6GtIeKG&noteId=PMNPj6nnxE) | 60 | mixed | Suggests ordinary tool training as an alternative source of the reported effect. Broad writing concerns are less informative. |
| [vWNy](https://openreview.net/forum?id=Ztx6GtIeKG&noteId=zu2l79i4Mi) | 70 | substantive | Checks whether a final positive fraction actually counts transitions from below zero. The denominator changes the claim. |
| [A5i2](https://openreview.net/forum?id=Ztx6GtIeKG&noteId=AG07hrQe8x) | 70 | substantive | Tests whether the truncated prefix events form a partition and asks for alternative openers. This affects the definition of the score. |

<!-- checked pages=1-21 reviews=all discussion=all -->
