# OPQAD — Recovering Capability under KV-Cache Quantization via On-Policy Quantization-Aware Distillation

Coverage | Paper: pp. 1–31, all extracted text including references and appendices. Later revised tables and detailed rebuttals cited by the authors are absent from this snapshot | Reviews: 3/3 | Discussion: 6/6 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · fIpuldQA06](https://openreview.net/pdf?id=fIpuldQA06) · [Accept](https://openreview.net/forum?id=fIpuldQA06&noteId=uJIpXdsYLQ)

## Can a diagnostic earn a contribution on its own?

The authors start with a negative result. On BroRL 1.5B the K2V3 cache cuts the three-AIME average from 42.85 to 11.39. Off-policy forward KL reaches 24.44, recovering 41.5% of the loss. [Sections 2–3, pp. 2–6](https://openreview.net/pdf?id=fIpuldQA06#page=2) diagnose an uneven flattening, severe suppression of a few high-confidence tokens, hidden-state deviations and mismatch between training and inference prefixes. They train on student prefixes with reverse KL, align layer outputs after dividing each by the square root of its norm and penalize the squared positive log probability gap beyond a factor of four for the teacher's top four tokens. [Appendix C](https://openreview.net/pdf?id=fIpuldQA06#page=24) shows why the latter can supply a gradient when reverse KL becomes insensitive. This is a gated weighted sum of squared log ratios, distinct from squaring an aggregate divergence.

[Table 12](https://openreview.net/pdf?id=fIpuldQA06#page=21) has a strong negative control. On Qwen3-4B independent Gaussian noise matched to top-64 logit variability gets top-1 agreement near quantization, 0.826 versus 0.823, yet entropy is 0.232 versus 0.471 and the reverse/forward KL ratio 0.88 versus 2.51. Matching one output statistic leaves the proposed explanation vulnerable to others. This rules out that noise model. [Table 15](https://openreview.net/pdf?id=fIpuldQA06#page=23) finds 53 right-to-wrong arithmetic substitutions among 62 checkable events out of 1,586 candidates. A fixed suffix cannot measure how often free generation would recover. [Table 16](https://openreview.net/pdf?id=fIpuldQA06#page=24) finds a large on/off difference on student prefixes at 8K, conditional on reaching that length.

## What reviewers wanted to isolate

- [KfyX](https://openreview.net/forum?id=fIpuldQA06&noteId=CiXf170aOM) saw the linked diagnoses as the strength. They requested component replication beyond BroRL, matched rollout lengths and memory profiling, effective-rate comparisons to stronger cache methods, other architectures and extension to recurrent or sparse states and post-training. [Table 5](https://openreview.net/pdf?id=fIpuldQA06#page=15) already explains why nominal labels can mislead. At 32K on Qwen, K2V3 uses 4.17 effective bits per element with protected layers, OSCAR takes 2.38. [Table 2](https://openreview.net/pdf?id=fIpuldQA06#page=7) gives Qwen4B Math Avg 42.36 after K2V3 recovery versus 61.39 for OSCAR before recovery. [Table 4](https://openreview.net/pdf?id=fIpuldQA06#page=9) measures 9.7% more training time in a separate B300 OSCAR setup with 25% longer responses. The added loss cost alone cannot be inferred from it.
- [jxCA](https://openreview.net/forum?id=fIpuldQA06&noteId=ZQXwfKtfvm) credited the Gaussian control and asked the most discriminating question. At fixed teacher support, threshold, rollouts and training cost, does squaring help over the same unsquared penalty? [Table 20](https://openreview.net/pdf?id=fIpuldQA06#page=26) shows six versus 27 extreme inversions with versus without the term despite identical 0.889 top-1 agreement. This isolates adding targeted protection. It leaves the exponent open. They also requested problem-paired task intervals, keeping all 16 responses per AIME problem together. [Tables 2–3](https://openreview.net/pdf?id=fIpuldQA06#page=7) include a 2.50-point on-policy loss gain and just 1.17 points for 8B OSCAR math. Trajectory intervals for inversions answer a different question.
- [LQ1N](https://openreview.net/forum?id=fIpuldQA06&noteId=2ouQCqK8TV) questioned novelty of familiar ingredients and requested K2V2, K3V2 and K3V3. [A follow-up to jxCA](https://openreview.net/forum?id=fIpuldQA06&noteId=IBnm00reIh) reports positive paired intervals for K3V2, K3V3 and a hybrid Mamba2 model, plus improvements with NVFP4 and a replicated 4B ablation. It does not provide the numerical comparisons or isolate K2V2.

[The revision notice](https://openreview.net/forum?id=fIpuldQA06&noteId=tQcrkfUhNI) and [authors' summary](https://openreview.net/forum?id=fIpuldQA06&noteId=Au1H1Yxqts) report further controls, reviewer confirmations and a jxCA score rise. The archived thread has [reminders](https://openreview.net/forum?id=fIpuldQA06&noteId=Sq7jsKO2VA), [chair outreach](https://openreview.net/forum?id=fIpuldQA06&noteId=uX9ApXCLgX) and [another reminder](https://openreview.net/forum?id=fIpuldQA06&noteId=TMv8xuitTt), but lacks those detailed exchanges. The archived PDF's [Appendix E.2–3](https://openreview.net/pdf?id=fIpuldQA06#page=30) covers related work. The [chair](https://openreview.net/forum?id=fIpuldQA06&noteId=QKwyu4hpFG) explicitly credits the diagnosis and partial recovery.

## Carry forward

Separate the discovery of a correctable failure from the choice of its remedy. Keep a diagnostic where a matched alternative predicts the wrong direction. Then compare two remedies aimed at the very same events. That last control is essential to claiming a particular loss shape earns its place.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [KfyX](https://openreview.net/forum?id=fIpuldQA06&noteId=CiXf170aOM) | 60 | substantive | Connects cross-model component tests to matched rollout lengths and effective storage. Little subsequent checking. |
| [jxCA](https://openreview.net/forum?id=fIpuldQA06&noteId=ZQXwfKtfvm) | 70 | substantive | Isolates squaring while fixing support, threshold, rollouts and training cost. |
| [LQ1N](https://openreview.net/forum?id=fIpuldQA06&noteId=2ouQCqK8TV) | 60 | substantive | Specifies intermediate key and value rates to check how far a familiar recipe transfers. |

<!-- checked pages=1-31 reviews=all discussion=all -->
