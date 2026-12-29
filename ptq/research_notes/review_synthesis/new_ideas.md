# Which rejected quantization ideas are worth pursuing?

**I would read Beyond Full Imitation first for a training project and ReplaySSM first for a new way to design inference.** For a small experiment, the best pairing was Beyond Shadow Weights and Contextual Utility. I tried the question they raise on GPT-2. Choosing the eight best weight edits individually could make a model worse even when every edit scored positively. [Experiment and limitations](code_steps.md)

I used the standard behind the earlier interest in QUASAR and Disaggregated Quantization. Can the idea be explained in a sentence, does it change what the algorithm is allowed to do, and would it still raise an interesting question if this implementation lost? The main selection comes from the 345 formal rejections in the ICLR 2027 quantization catalog (workspace file `ptq/research_notes/review_synthesis/ICLR%202027%20quantization%20submissions.csv`). I excluded withdrawals, desk decisions and the 25 examples in the earlier [ablation](negative_directions.md) and [setback](quantization_setbacks.md) reports. Three earlier rejections are marked by year.

These are selected ideas with evidence behind them. A rejection is a decision on a particular submission. Priority, replicability and the prospects for a new paper are separate questions. Numbers below come from the authors unless identified as my calculation or experiment. The [archive description](README.md#coverage-and-limits) explains the snapshots. Some live OpenReview pages require browser verification.

## 1. Which changes should a quantized model be allowed to keep?

**Beyond Full Imitation (DQ-OPD).** Suppose the base model gives a token 10% probability and fine-tuning raises that to 40%. Quantization might pull it back to 20%, or push it on to 50%. Ordinary teacher matching penalizes both. DQ-OPD applies its corrective reward in the first case. The second could still be overconfidence, which is why this distinction deserves testing. The method retains a regularizer.

In the [matched sweep](https://openreview.net/forum?id=L9KtDDbUfr&noteId=acB6LZZBNH) the Qwen3-8B quantized student, training settings and reward scale are held fixed within each pair. The mask changes. I counted **15 wins in 16 task-by-scale comparisons** on AIME 2024, AIME 2025, GPQA and MMLU-Pro. These reuse four tasks and are correlated. The only loss is on GPQA at the highest reward scale.

| Reward scale | Unmasked mean | Directional mean | Difference in points |
|---:|---:|---:|---:|
| 1 | 61.15 | 63.18 | +2.03 |
| 1.25 | 62.11 | 64.41 | +2.30 |
| 2 | 60.09 | 63.39 | +3.30 |
| 4 | 57.86 | 64.55 | +6.69 |

The difference at 4 is mostly the unmasked run deteriorating. The useful claim is that masking tolerated a stronger correction. Checkpoints were picked for highest evaluation mean every 20 steps. At 30B the two matched gains were only 0.89 and 0.77 points. The [chair](https://openreview.net/forum?id=L9KtDDbUfr&noteId=QBSu51xA6c) questioned transfer across post-training recipes and novelty over on-policy distillation. [Decision](https://openreview.net/forum?id=L9KtDDbUfr&noteId=LSwelSkkUD)

**Two related results change what I would try.**

- [TIGER-Q](https://openreview.net/forum?id=PTL1u5Zn05&noteId=uqLhvTiUVd) reads the difference between base and fine-tuned weights as a clue to which directions matter. A three-bit WizardMath-7B setting scored 39.42 on GSM8K against SINQ's 36.39, while C4 perplexity was 10.54 versus 10.51. The [chair](https://openreview.net/forum?id=PTL1u5Zn05&noteId=hiuxTyHtB4) questioned using training changes to estimate present activation statistics. [Decision](https://openreview.net/forum?id=PTL1u5Zn05&noteId=987xCd5MFy)
- [LFQ, ICLR 2026](https://openreview.net/forum?id=25B8Se2kH1&noteId=E2biiO3WrJ) optimized the final block through a frozen output head. On Qwen2.5-7B-Instruct, MATH500 Avg@8 improved in all six method and bit-width combinations, by 1.02 to 3.45 points. The [chair](https://openreview.net/forum?id=25B8Se2kH1&noteId=o6japfag5H) wanted broader sampling and stability tests. [Decision](https://openreview.net/forum?id=25B8Se2kH1&noteId=AVDbZEgTTj)

**The experiment I would fund first.** Cache the inputs to the last block of a three-bit instruction model. On identical prefixes, measure how fine-tuning changed the log odds between two likely next tokens. Fit the same quantization scales four ways. Use ordinary teacher matching, add a penalty when quantization undoes that change, shuffle the directions within bins of equal change magnitude, and use magnitude alone. Keep an ordinary teacher loss in every arm to limit overshoot. Choose settings on separate validation prompts. Count answers repaired and answers broken on held-out math and instruction following. Stop if the shuffled or magnitude-only version ties. [DAQ](https://arxiv.org/abs/2603.22324) already protects directions in weight space. The question here is whether the direction of a behavioral change matters enough to improve a fixed-size PTQ checkpoint.

## 2. Can a model read cheap memory without inheriting its errors?

**ReplaySSM** is closest in spirit to Disaggregated Quantization. A recurrent model uses its memory twice. It produces today's answer and provides the starting point for tomorrow's update. ReplaySSM keeps a precise checkpoint and a short log of recent inputs. A low-bit copy can serve ordinary reads while the next checkpoint is computed from the more precise state. [Paper](https://arxiv.org/abs/2610.13778) · [Code](https://github.com/Johnny-Liou/ReplaySSM)

| Qwen3.5-4B output KL, lower is better | 1K tokens | 8K | 32K | 128K |
|---|---:|---:|---:|---:|
| DSQ-INT4 fed back at each step | 0.51 | 7.9 | Diverged | Diverged |
| DSQ-INT4 reads, FP16 updates with stochastic rounding | 0.018 | 0.021 | 0.021 | 0.025 |

The [rebuttal comparison](https://openreview.net/forum?id=8bCJW8E9CL&noteId=xakG6QXeHG) uses DSQ without fine-tuning. The second row spends extra storage and changes the update schedule. The [chair](https://openreview.net/forum?id=8bCJW8E9CL&noteId=wrGFwI6prM) saw little speed benefit at small batches and diminishing benefit once attention traffic dominates beyond about 80K tokens. [Decision](https://openreview.net/forum?id=8bCJW8E9CL&noteId=c426kck0qW)

**NormFix** explains a second way that low precision can damage memory. In a delta-rule update, quantizing a normalized key changes the effective update strength from β to β times the key's squared length. Dividing β by that squared length compensates. On Qwen3-Next-80B-A3B-Instruct the [authors report](https://openreview.net/forum?id=HOyAPHHe3q&noteId=P1oBFbWTwJ) recovering 80.7% of the RULER loss from INT4 keys. The [chair](https://openreview.net/forum?id=HOyAPHHe3q&noteId=dj2hQRSC7e) pointed out that retaining BF16 keys was faster and more accurate. [Decision](https://openreview.net/forum?id=HOyAPHHe3q&noteId=KFuWOYAWnQ)

**What remains open.** Can just a few recurrent heads carry precise checkpoints? On a hybrid model, replay identical inputs twice, first injecting rounding only in reads and then only in updates. Spend a fixed number of extra bytes on heads where an isolated perturbation persists longest. Compare against random heads, largest immediate error and uniform precision. Keep keys in BF16 initially to isolate state errors. Measure long-context retrieval, physical bytes, traffic and latency separately. Ample HBM helps store two versions, but an older GPU may still lose time replaying inputs.

## 3. A good change can become a bad second change

**Beyond Shadow Weights (QAR).** Lowering the learning rate can make a jump between integer codes rarer while leaving the jump just as large. That makes *which* weights cross a boundary a direct optimization choice. At two bits on Qwen2.5-0.5B the [authors](https://openreview.net/forum?id=VQXQTBmP5X&noteId=IDPULP1zhT) report that the top tenth by relative update magnitude accounted for 96% of transitions under amplification versus 23% with direct quantized training. At roughly 29,800 changes per step the [tuning losses](https://openreview.net/forum?id=VQXQTBmP5X&noteId=C1aKbdUvZM) were 5.697 and 6.078. The latter is interpolated. On Llama-2-7B at four bits, the three-seed C4 loss gap was just 0.003. Both methods save the shadow copy. [Chair](https://openreview.net/forum?id=VQXQTBmP5X&noteId=9mBX15DSLw) · [Decision](https://openreview.net/forum?id=VQXQTBmP5X&noteId=m6dpTR5YEy)

**Contextual Utility.** On a three-bit Llama-3.2-3B, the authors measured each proposed replacement exactly in isolation. Adding those estimates for the 134 changes chosen by the optimizer missed the actual ARC-KL result by 1.268. For 32 random sets of the same size, mean absolute error was 0.0735. **Testing random combinations understated the error at the chosen combination by about 17×.** A simple saturation model removed 83–92% of the error, so the number alone says little about the value of an expensive interaction model. [Rebuttal and downstream null results](https://openreview.net/forum?id=W7ENwItdpD&noteId=ba2BlwsK09) · [Chair](https://openreview.net/forum?id=W7ENwItdpD&noteId=Sgl9UXk5VJ) · [Decision](https://openreview.net/forum?id=W7ENwItdpD&noteId=WiAoyfezs5)

**My test.** I translated this into a much smaller question about editing individual weight codes. Imagine eight proposed corrections all aimed at the same error. Once one works, the other seven may overshoot. The [GPT-2 pilot](code_steps.md) compares acting on the original list, revising the list after each choice and revising only a shortlist. The units and objectives differ from both papers.

## 4. Should every token have the same expert budget?

**BMoEQ.** On Qwen3-30B-A3B, I compared the three selection rules in the [authors' sweep](https://openreview.net/forum?id=c3FJN8d9Wz&noteId=zyN3a3TO8p). At the three-bit setting with 87.5% low-precision execution, WikiText-2 perplexity was 15.49 for a fixed number of high-precision experts, 10.11 for a router threshold and 10.06 after adding the token norm. Across all seven three-bit settings, adding the norm to thresholding changed perplexity by at most 0.05. At two bits, fixed count actually wins four of seven comparisons against the full rule.

The norm multiplies every expert's score for a token by the same positive number. It can change **how many** experts qualify, never their order. The threshold also varies by layer. The [chair](https://openreview.net/forum?id=c3FJN8d9Wz&noteId=J5YK45r4x7) questioned the independent contribution of runtime adaptation. [Decision](https://openreview.net/forum?id=c3FJN8d9Wz&noteId=CVtzVZc32I)

**Config-Owen** changes what one upgrade buys. Choose the precision of an expert's gate, up and down matrices as a set. At 2.30 reported bits, [joint versus separate scoring](https://openreview.net/forum?id=nVAjpjQ5y1&noteId=LOXwUmjFzv) improved the reported mean from 63.27 to 67.41 on DeepSeek-VL2-S and 60.55 to 62.74 on Kimi-VL. Against a different baseline, PMQ, the [advantage](https://openreview.net/forum?id=nVAjpjQ5y1&noteId=QgzMEFLZOf) shrank to 0.18 points on DeepSeek-VL2-L. The [chair](https://openreview.net/forum?id=nVAjpjQ5y1&noteId=L7yfIfYwqK) wanted stronger quantizers and better calibration evidence. [Decision](https://openreview.net/forum?id=nVAjpjQ5y1&noteId=u01l062aUx)

**The decisive control.** Record the number of upgrades given to each token. Shuffle those counts across tokens within each layer and batch, keeping the same expert ranking within each token. If quality survives, the useful part may be the layer budget. If it falls, predicting when a token needs more bits is worth pursuing. Then count distinct bit planes fetched per batch, since several tokens can share a load. [Joint allocation](https://arxiv.org/abs/2612.20436) and [runtime precision control](https://arxiv.org/abs/2610.21378) already have close precedents.

## Two earlier rejections worth remembering

- **PatternKV, ICLR 2026.** Represent a cached value as a prototype plus a small residual, with the option to quantize it directly instead. In a [threshold sweep](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=xedxURuQ1h), prototype use rose from 94.72% to 97.17% while GSM8K fell from 76.87% to 10.01%. Forcing every value through the prototype scored 0.30%. The threshold changes which entries qualify, so coverage alone cannot explain the collapse. Test whether shuffling the exceptions within each head destroys the gain. [Efficiency concerns](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=d0iBCRogpZ) · [Decision](https://openreview.net/forum?id=mzLJ1XVNNj&noteId=XI41qHWB7T)
- **The Super Weight, ICLR 2025.** In [Table 1](https://arxiv.org/html/2411.07191v1), deleting one Llama-7B weight raised WikiText-2 perplexity from 5.67 to 1,211.11. Deleting the other 7,000 largest brought it to 6.08. An [independent study, §4.3](https://cdn.amazon.science/ea/2c/a69eea7747d6a1ad231065453f56/superweights-colm2026-camera.pdf#page=5) reproduced severe deletion effects on five models using published coordinates. The [chair](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=9tCo14UeDJ) questioned the modest practical quantization gains. A better test for allocating scarce bits is how much accuracy comes back when the weight is restored in an already quantized model. [Decision](https://openreview.net/forum?id=0Ag8FQ5Rr3&noteId=FoD8UGTqVA)
