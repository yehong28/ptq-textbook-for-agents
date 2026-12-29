# Tokens, Numbers, or Words? Benchmarking How Large Language Models Express Uncertainty

Coverage | Paper: pp. 1–27, all extracted text including references, through Appendix I | Reviews: 3/3 | Discussion: 12/12 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · d8YA40OtHW](https://openreview.net/pdf?id=d8YA40OtHW) · [Reject](https://openreview.net/forum?id=d8YA40OtHW&noteId=oHT5MfrpUg)

## Can the judge answer the question itself?

The authors compare 80 configurations on MMLU-Pro. [§2.1](https://openreview.net/pdf?id=d8YA40OtHW#page=4) uses average log probability over the whole response, a numerical confidence report, or a second model interpreting verbal hedges. [Appendix F](https://openreview.net/pdf?id=d8YA40OtHW#page=19) requests both forms in a single generation. The [judge](https://openreview.net/pdf?id=d8YA40OtHW#page=20) sees the question and the answer with the numerical score removed. One generation of the target model still entails another inference call. The intended comparison concerns confidence in a specific answer, measured by calibration error and ability to rank wrong answers above correct ones in uncertainty.

[§3.6](https://openreview.net/pdf?id=d8YA40OtHW#page=7) reports linguistic uncertainty best on calibration in 54 configurations and on ranking in 64. Token scores are missing on some APIs. [§3.1](https://openreview.net/pdf?id=d8YA40OtHW#page=6) also notes instruction violations predict failure, a cue the judge can use. [Extraction](https://openreview.net/pdf?id=d8YA40OtHW#page=21) discards about 17% on average. [Appendix G](https://openreview.net/pdf?id=d8YA40OtHW#page=22) resamples a different model's outputs, which tests sample size but cannot dismiss selection on format failure.

## Why the two engaged reviewers diverged

[NiXR](https://openreview.net/forum?id=d8YA40OtHW&noteId=b9fAd17vCP) values the benchmark and asks about task breadth, updated models, correlations on individual questions, training exposure, task difficulty and paired reasoning settings. Most incisively, hold the hedge fixed and change truth. [Appendix H](https://openreview.net/pdf?id=d8YA40OtHW#page=23) only used unverifiable sentences. The [scope reply](https://openreview.net/forum?id=d8YA40OtHW&noteId=ZB5tiozmvd) narrows generality. In [the new experiment](https://openreview.net/forum?id=d8YA40OtHW&noteId=5ytxzFw4Jr), 30 matched statement sets give a 31.46-point confidence change with hedge strength at fixed content, and **8.27 points for truth at fixed hedge** (95% interval 3.61–13.45). The judge uses both. This does not quantify contamination on the actual benchmark. That reply also finds moderate within-question score correlations across methods. [Further clarification](https://openreview.net/forum?id=d8YA40OtHW&noteId=j5i9uUtxvt) concedes joint changes in accuracy and calibration.

In [follow-up](https://openreview.net/forum?id=d8YA40OtHW&noteId=aT4W2nJU7h) NiXR asks for debiasing, matched switches and loss, questioning the rebuttal's AI assistance and allowing for translation. The [authors](https://openreview.net/forum?id=d8YA40OtHW&noteId=nMudCcU9UL) confirm ChatGPT polishing of earlier wording and say this response was unaided. They report a Qwen3.8-27B toggle and explain why confidence in a selected answer cannot recover the correct option's log probability. [NiXR](https://openreview.net/forum?id=d8YA40OtHW&noteId=Xfkv5JAiFj) accepts this correction and informally moves toward 3.5. The [paper disclosure](https://openreview.net/pdf?id=d8YA40OtHW#page=10) covers writing and LaTeX.

[XKuW](https://openreview.net/forum?id=d8YA40OtHW&noteId=31UfyKCiY2) checks the strongest claims against [Tables 3](https://openreview.net/pdf?id=d8YA40OtHW#page=26) and [4](https://openreview.net/pdf?id=d8YA40OtHW#page=27). The [authors concede](https://openreview.net/forum?id=d8YA40OtHW&noteId=u5dGTCOA3X) the purported 67% example is wrong. The reasoning Qwen3-235B row is 88.0%, above GPT-4.1's 79.1%. The non-reasoning row at 72.8% has worse calibration on all three methods. Similarly the MoE pair gives better linguistic ranking but worse calibration without reasoning. Although this reply says the matched judge result is unavailable, the parallel NiXR reply reports it. [Bootstrap checks](https://openreview.net/forum?id=d8YA40OtHW&noteId=X0LqYpvpDd) reverse the linguistic advantage for Qwen3-4B reasoning on AUROC, −0.021 [−0.039, −0.004] versus token uncertainty. Answer-only scoring remains untested. The [empirical contribution defense](https://openreview.net/forum?id=d8YA40OtHW&noteId=2wpIv32mr1) leaves [XKuW opposed](https://openreview.net/forum?id=d8YA40OtHW&noteId=pxFIAWLyFS).

[Uo8n](https://openreview.net/forum?id=d8YA40OtHW&noteId=inZYDq2Jn1) sees reference value despite obvious findings. [Authors](https://openreview.net/forum?id=d8YA40OtHW&noteId=nxl8B6PYl8) emphasize exceptions. [NiXR's chair summary](https://openreview.net/forum?id=d8YA40OtHW&noteId=9Wz0ppuX6q) discounts the brief positive review. The [chair](https://openreview.net/forum?id=d8YA40OtHW&noteId=ynVLXixeMI) reports Uo8n moving 4 to 3 and NiXR later leaning against acceptance. Only Uo8n's 3 and NiXR's favorable final public follow-up are visible here. Retain the chair's account separately. The chair treats evaluator validity as decisive.

## PTQ lesson

[§3.9](https://openreview.net/pdf?id=d8YA40OtHW#page=9) is descriptive for selected Qwen3 pairs. In Table 4, 14B AWQ shifts token calibration error from 0.292 to 0.319 but linguistic error from 0.247 to 0.249. Specify absolute or relative margins and pair questions before claiming equivalence. When a judge can independently solve the problem, cross the intended signal with correctness and measure both effects.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer NiXR](https://openreview.net/forum?id=d8YA40OtHW&noteId=b9fAd17vCP) | 80 | substantive | Designs a crossed judge test, engages with its unwelcome result, requests a matched switch and retracts an assumption about available logits. The informal assessment conflicts with the chair account. |
| [Reviewer XKuW](https://openreview.net/forum?id=d8YA40OtHW&noteId=31UfyKCiY2) | 80 | substantive | Independently verifies model rows, catches two contrary claims and explains why unverified statements miss a confound. The cited prompt concerns the hedge diagnostic, distinct from the main judge prompt. |
| [Reviewer Uo8n](https://openreview.net/forum?id=d8YA40OtHW&noteId=inZYDq2Jn1) | 50 | superficial | Values a broad reference despite intuitive findings. Gives no concrete check of measurement validity. Brevity leaves authorship indeterminate. |

<!-- checked pages=1-27 reviews=all discussion=all -->
