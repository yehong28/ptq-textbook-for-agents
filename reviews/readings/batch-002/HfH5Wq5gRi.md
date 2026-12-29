# Rescuing Regrettable Rejections — Relaxed Acceptance for Speculative Decoding

Coverage | Paper: pp. 1–20, all extracted text including references and appendices. The archived manuscript includes the prefix rule removed during discussion | Reviews: 4/4 | Discussion: 9/9 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · HfH5Wq5gRi](https://openreview.net/pdf?id=HfH5Wq5gRi) · [Reject](https://openreview.net/forum?id=HfH5Wq5gRi&noteId=SeGWSfMS2f)

## When the event of interest is a counterfactual

Lossless speculative decoding discards the rest of a proposed block after a mismatch. What if continuing from that draft token would reach the same answer at the same quality? [Section 3.1](https://openreview.net/pdf?id=HfH5Wq5gRi#page=4) gives this unusually clear definition for greedy generation. It also explains why an override is cheap. Later logits in the verification pass are already conditioned on that draft token. Exactness is surrendered. Under sampling even the replacement token is a draw from a residual distribution.

[Equations 1–4, pp. 5–6](https://openreview.net/pdf?id=HfH5Wq5gRi#page=5) rescue a mismatch through a tokenizer whitelist, mutual confirmation or an offline table of recurring order swaps. Mutual confirmation requires the target to give the proposal at least 0.1 probability and the draft to give the replacement at least 0.2. Numbers, operators and negations are vetoed. [Appendix A.2](https://openreview.net/pdf?id=HfH5Wq5gRi#page=15) specifies exceptions for code and domain calibration. The thresholds were chosen using 600 judge-labeled rejections from a Qwen3-4B model and its AWQ copy.

[Tables 1–3](https://openreview.net/pdf?id=HfH5Wq5gRi#page=7) use two larger Qwen-derived pairs with smaller four-bit AWQ drafts in vLLM, eight proposals per block. The original combined rules gain 3.5–12.8% over lossless decoding. Order tables add little. Mean accuracy stays within 0.4 points yet DeepSeek's ZebraLogic accuracy drops 8.5 and 5.5 points at the two temperatures. A prefix test can corrupt inflections and structured answer keys. [Appendix A.3](https://openreview.net/pdf?id=HfH5Wq5gRi#page=17) times only the full-batch interval at batch eight and initially measures quality once at other batch sizes. Three throughput runs cannot quantify accuracy variability.

## How four reviewers tested the claim

* [GorL](https://openreview.net/forum?id=HfH5Wq5gRi&noteId=w9YQTHFOQ0) observed that the judge saw the actual continuation only. The [authors](https://openreview.net/forum?id=HfH5Wq5gRi&noteId=Xt98WaU7xt) generated both branches for all 600. On automatically gradable cases, 88% of rejections labeled regrettable preserved the final answer. **So did 84% of those labeled justified.** The four-point separation gives little reason to trust the labels as a discriminator. Equal final answers also leave reasoning quality open. Excluding the 6.7% evaluation overlap with threshold selection preserved the new aggregate verdict. Three greedy repeats produced only two numerical paths.
* [6F1K](https://openreview.net/forum?id=HfH5Wq5gRi&noteId=lByol5LGdD) wanted a conservative target-only sweep and a quality margin. The [new protocol](https://openreview.net/forum?id=HfH5Wq5gRi&noteId=4YQQJb5d5R) requires a paired 95% lower bound above −1 point on the nine-task mean across three runs, on Qwen3 without the prefix rule. The [reply](https://openreview.net/forum?id=HfH5Wq5gRi&noteId=1tlD5gR8Ru) shows why the comparator changes the conclusion. At temperature 0.6, the old target-only 0.1 test now misses with a lower bound of −1.06. Yet a threshold of 0.2 passes and gains 13.3% versus 3.2% for the revised method. The [revision notice](https://openreview.net/forum?id=HfH5Wq5gRi&noteId=nQ7ZYyVggz) also retracts an exception for SpecDec whose bound missed by 0.03. A mean margin leaves individual tasks unprotected. The original DeepSeek failure needs its own full rerun.
* [kLFg](https://openreview.net/forum?id=HfH5Wq5gRi&noteId=s85cIZWpyp) pressed on systematic errors, tokenizer transfer and changed answers. The [response](https://openreview.net/forum?id=HfH5Wq5gRi&noteId=sGnuoLIrO3) reports problems with changed answers, since multiple edits on one trajectory are dependent. Even greedy target alone versus lossless changed 25.4% in one run. The revised method changes 31.7–32.5%, with both correct-to-wrong and wrong-to-correct transitions. Net accuracy conceals this churn. A new tokenizer still lacks validation. Deferred checks, calibration-based CSD and learned judges remain outside the matched comparison.
* [ceG2](https://openreview.net/forum?id=HfH5Wq5gRi&noteId=ezyENg0Dz6) questioned the taxonomy, article substitutions and need for both probabilities. The [reply](https://openreview.net/forum?id=HfH5Wq5gRi&noteId=7U35roqzcy) reports a paired 1.04-point sampling gain from adding the draft condition at fixed target threshold. The [reviewer follow-up](https://openreview.net/forum?id=HfH5Wq5gRi&noteId=f8aLsSo1vI) then challenged semantic equivalence and time per answer. The [authors](https://openreview.net/forum?id=HfH5Wq5gRi&noteId=VxMK6Wzw8C) restored missing context for the disputed adjective, which came from the prompt, and reported 1.0–2.8% fewer tokens and 5.1–10.7% shorter total time over 3,262 questions at batch 128. That addresses length inflation on this workload. The [chair](https://openreview.net/forum?id=HfH5Wq5gRi&noteId=r8YyckSHLl) records no score changes and residual concerns about heuristics and transfer.

## What survives

The most promising evidence is [joint use with FSD](https://openreview.net/forum?id=HfH5Wq5gRi&noteId=vXqrNC5wv0). In greedy decoding 13.6% of rejected positions are unique to the proposed rule. Combining them raises the measured gain from 7.8% to 10.0% while clearing the mean margin. For PTQ, when two detectors tie, measure their overlap and the downstream cost of each unique subset. Compare the union against relaxing one threshold to the same intervention rate. Validate by branching from the **same** state, including a negative-label sample.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [GorL](https://openreview.net/forum?id=HfH5Wq5gRi&noteId=w9YQTHFOQ0) | 70 | substantive | Sees that only one continuation was judged and elicits paired generation for both branches. The counterfactual matters directly. |
| [kLFg](https://openreview.net/forum?id=HfH5Wq5gRi&noteId=s85cIZWpyp) | 60 | substantive | Presses on tokenizer transfer and the difference between changed answers and individual edits. No independent run. |
| [ceG2](https://openreview.net/forum?id=HfH5Wq5gRi&noteId=ezyENg0Dz6) | 70 | substantive | Challenges the need for both probabilities and revisits practical value after the paired comparison. Taxonomy objections alone would be weak. |
| [6F1K](https://openreview.net/forum?id=HfH5Wq5gRi&noteId=lByol5LGdD) | 70 | substantive | Proposes a conservative target-only sweep and a quality margin that can falsify a speed claim. The numerical protocol comes from the reply. |

<!-- checked pages=1-20 reviews=all discussion=all -->
