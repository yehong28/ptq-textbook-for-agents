# Negative results in quantization

A model can predict the next word almost as well as before and still forget a fact from earlier in the conversation. Which test would catch that? Each case shows where a promising idea fell short and suggests a way to check it.

[Read the ICLR reviews](../../output/negative-results.html#iclr)

ICLR quotations reproduce excerpts from the linked reviews and reviewer follow-ups. Bold emphasis is added. Some reviewers asked for tests that the authors reported later. The surrounding text gives the results and our interpretation. [Review archive](https://huggingface.co/datasets/nielsr/iclr-2027-reviews/tree/9327bcfeb5c759588e93a604557e80a186d9e612) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

[Filter by venue across both books](../../output/negative-results.html) · [Post-Training Quantization](../../output/post-training.html#negatives) · [Quantization-Aware Training and Fine-Tuning](../../output/qat-finetuning.html#negatives)

## ICLR results by benchmark

Follow the method link to see the reviewer’s words and the numerical comparison. We inferred the primary benchmark and secondary checks from each paper. Weight estimates count only parameter codes before overhead. A rejected submission can contain useful positive results, and a reviewer’s concern alone cannot explain the decision.

| Primary benchmark | Idea | Model in the comparison | What changed the conclusion? |
| --- | --- | --- | --- |
| Long context | [SIEVE](../../output/negative-results.html#iclr/M33a4XnrZE) | Llama-3.1-8B | At 128K, the method with the smallest attention error scored 0.442 on retrieval. A denser alternative scored 0.942. |
| Multitask accuracy | [DRQ](../../output/negative-results.html#iclr/Loi7z1kAY2) | Llama-3.2-3B and Llama-3.1-8B | Refining the codes for layer error alone lowered accuracy in all three comparisons. Accounting for changes in the input reversed the result. |
| Multitask accuracy | [PPCC](../../output/negative-results.html#iclr/dbB7Ni8kVL) | Llama-3.1-8B | With HIGGS, perplexity improved from 18.94 to 15.82 while the four-task average fell 7.73 points. |
| Output fidelity | [QUASAR](../../output/negative-results.html#iclr/Dhg6TEC1WG) | Qwen3-4B-Thinking | Clipping search alone accounted for about 97% of the two-bit loss reduction. At four bits, weighting alone beat search alone. |
| Output fidelity | [TReQ](../../output/negative-results.html#iclr/m6tf9gModK) | Qwen3-8B | Compared with WUSH, the repair reduced prediction error on new conversations by 36.53% in INT4 and increased it by 12.97% in MXFP4. |
| Output fidelity | [TraceKV](../../output/negative-results.html#iclr/qSAFcuWbeQ) | Qwen3-4B and DeepSeek 8B | The benefit of a 32-token preview faded by tokens 65–128. Both models still solved more MATH-500 problems. |
| Perplexity | [KVLoRA](../../output/negative-results.html#iclr/FYmK6zNgGt) | TinyLlama-1.1B | Perplexity recovered to 11.40, close to the original 10.40. The best adapter found 12 codes where the original found 170. |
| Perplexity | [ResCom](../../output/negative-results.html#iclr/KzeQR3Rqgi) | Llama-3-8B | Showing the repair only the rounded input made perplexity worse. Showing it what rounding removed brought perplexity down to 7.147. |
| Perplexity | [RoleQ](../../output/negative-results.html#iclr/QsD8PLNCMA) | Qwen3-8B | The initial 6.11-point perplexity advantage shrank to 0.15 after both methods trained their scales. |
| Reasoning | [Self-training](../../output/negative-results.html#iclr/J09wbKGDLf) | Gemma 4 12B | On the selected problems, the same four-bit student gained 21.4 points from BF16 solutions and 2.5 from four-bit solutions. |
| Reasoning | [Ternary recovery](../../output/negative-results.html#iclr/2j2PCoIKdi) | Qwen3-1.7B | The model closest to the teacher scored 41.02% on GSM8K. The least similar scored 47.81%. |
| Serving efficiency | [IncMoE](../../output/negative-results.html#iclr/DIQey66k9W) | Mixtral-8×7B | At four bits read per weight on average, a fixed GPTQ model decoded faster and had lower perplexity. IncMoE led the task average by 0.24 points. |
| Serving efficiency | [RetryPrec](../../output/negative-results.html#iclr/ICN47EWhiX) | Qwen2.5-32B | Counting the memory of both models changed the best retry policy. On code, four-bit retries alone solved 86.78% versus 69.97% with a switch. |
| Serving efficiency | [TTQ](../../output/negative-results.html#iclr/klXcnEEMjl) | Qwen3-4B | The four-bit method kept the original weights during fitting. Peak memory reached 10.40 GiB versus 7.73 GiB for BF16. |
| Training loss | [FP4 pretraining](../../output/negative-results.html#iclr/eEicXkAWDk) | 60M, 130M and 1B | Protecting the last block reduced the training-loss gap in the two smaller models. At 1B the gap more than doubled. |

## Book I · Post-Training Quantization

### [1. Weight-only quantization](post-training/01-weights.md#negative-results)

#### A better scale loses its advantage after rounding

If the inputs are correlated, choosing a grid to preserve layer outputs should beat fitting weights independently. In [AdaRound, ICML 2020, Table 6](https://proceedings.mlr.press/v119/nagel20a/nagel20a.pdf#page=7), that change takes four-bit ResNet-18 from 23.99% to 42.89% ImageNet accuracy with nearest rounding. With adaptive rounding the same comparison is 68.60% to 68.62%. The second gain is smaller than the variation across runs.

**Control.** Cross scale selection with rounding on the same checkpoint. Measure time to a target as well as the converged score. An easier starting point may save fitting time even when the final advantage disappears. This example comes from vision.

#### Can a four-bit model need more memory than the original?

[TTQ: Activation-Aware Test-Time Quantization to Accelerate LLM Inference On The Fly](https://openreview.net/pdf?id=klXcnEEMjl)

Imagine choosing four-bit weights for a model that will spend the next few minutes completing a program. The calibration set you used last week contained mostly prose. Right now you have several hundred lines of exactly the code the model needs to continue. Could those lines tell you which weights you can afford to round aggressively?

To see why the input matters, take one weight in a linear layer. A rounding error of 0.01 changes its contribution to the output by 0.001 when the input is 0.1, and by 1 when the input is 100. A quantizer can spend more of its resolution on the channels where large inputs make errors expensive. AWQ usually estimates those channel statistics once, on a collection of examples chosen before deployment.

TTQ collects the statistics while reading each new prompt, a stage called prefill. It scales the weight columns according to the observed inputs, quantizes the scaled weights and accounts for the change of scale in the computation. The resulting low-bit weights stay fixed while the model generates the answer. A long answer gives the model many chances to reuse that work.

**What the prompt can tell you about the answer**

A fair prediction test has to hide the continuation from the quantizer. Even if attention prevents an early token from seeing a later one, a scale fitted to the entire sequence can carry information about later tokens back to the beginning. In a follow-up on SmolLM2-135M, the authors used only the observed prefix to prepare three-bit weights in groups of 32, then scored the unseen continuation on WikiText-2.

TTQ beat AWQ in eight of the nine combinations of prefix and continuation length. Hold the continuation at 128 tokens. With a 512-token prefix, perplexity fell from 24.65 to 23.47. With just 32 tokens to estimate the scales, it rose from 34.19 to 34.85. A short prompt may contain little evidence about what comes next. Even a long prompt can be misleading if the user pastes a page of code and asks for a plain-English explanation.

The accuracy case also depends on the precision. On the 1,319 GSM8K problems in Table 6, three-bit Phi-4-mini-instruct scored 59.36% with TTQ and 47.92% with AWQ. At four bits the scores were 75.97% and 74.83%, a difference of about one reported standard error for either score. This is where it matters how much the service pays for the extra fitting.

> “So against AWQ, TTQ **trades memory and speed for accuracy**.”
>
> [Reviewer NbnW · Official review](https://openreview.net/forum?id=klXcnEEMjl&noteId=7BkHrayxyx) · On the cost of fitting each prompt

**When the original and the four-bit copy have to fit at once**

**Primary benchmark** · Serving efficiency · Generate tokens quickly with fewer weight bits read per step. Include the time spent preparing the prompt when judging a whole request.

**Secondary checks** · Perplexity on WikiText-2, Penn Treebank and C4, plus GSM8K arithmetic accuracy. Lower perplexity means better prediction of the next token.

**Model and memory** · Qwen3-4B with four-bit weights for the measurements below. Peak memory was measured on 512 tokens. Request time was estimated for a 512-token prompt and a 128-token answer.

| Qwen3-4B | Peak memory | Request time, estimated |
| --- | ---: | ---: |
| Original BF16 | 7.73 GiB | — |
| AWQ, four bits | 2.67 GiB | 844.2 ms |
| TTQ, four bits | 10.40 GiB | 858.7 ms |

The memory arithmetic is almost visible in the table. The original Qwen3-4B model occupies 7.73 GiB at peak. The separately quantized AWQ model peaks at 2.67 GiB. TTQ needs access to the original weights to fit the next request, and it holds the newly quantized weights to decode the current one. The measured peak of 10.40 GiB is **3.9 times the AWQ peak**. A device with 8 GiB available could accommodate either baseline in this test and still run out of room preparing TTQ.

The time cost looks modest by comparison. The authors estimated the request times from measured prefill and decode rates on an RTX 5090. The difference is 14.5 milliseconds, about 1.7%. For a service handling several requests together, there is another question. A batch of prompts normally shares the same weight matrix. If each prompt has its own matrix, how much of that sharing survives?

These measurements come from three different model families. To decide whether to spend the extra memory, I would repeat the prefix-only quality test on the same checkpoint used for timing, then include a batch of unrelated prompts. One particularly useful comparison would share a single set of fitted scales across that batch. The result would tell us how much of the accuracy gain actually requires a private copy for every request.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=klXcnEEMjl) · [Quality test](https://openreview.net/forum?id=klXcnEEMjl&noteId=sZEpyLbv30) · [Peak memory](https://openreview.net/forum?id=klXcnEEMjl&noteId=YSU9xXi58p)

### [2. Activation quantization and outliers](post-training/02-activations.md#negative-results)

#### Giving every token a scale can miss the outlier

When tokens have different amplitudes, sharing one range across all of them wastes levels. On OPT-6.7B, moving from one activation scale per tensor to one per token raises the four-task mean from 39.9 to 42.5. On OPT-175B the ordering reverses, 32.3 to 31.7, far below 71.6 in FP16. Simulated per-channel INT8 reaches 71.4. See [SmoothQuant, ICML 2023, Table 1](https://proceedings.mlr.press/v202/xiao23c/xiao23c.pdf#page=3).

**Diagnostic.** Mark which features set the range of each token. If the same few channels dominate across rows, changing row scales leaves other entries crowded near zero. A per-channel simulation diagnoses this pattern. Moving the scale through the dot product still needs an implementation.

#### An asymmetric grid nearly fixes INT8 until the next model size

In [LLM.int8(), NeurIPS 2022, Table 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=6), vector-wise asymmetric quantization comes close to FP32 on a 6.7B fairseq model, with C4 perplexity 13.38 against 13.30. At 13B, FP32 improves to 12.45 while asymmetric INT8 worsens to 13.47. Symmetric INT8 reaches 16.48. Once exceptional feature dimensions run in higher precision, both grids reach 12.45.

**Test.** Plot the gain from changing zero points before and after isolating the exceptional columns. The larger-model comparison suggests that both remedies address some of the same errors. Other architectures can develop outliers at different sizes.

### [3. Calibration data](post-training/03-calibration.md#negative-results)

#### The same calibration examples help two methods and hurt a third

[PPCC: Price-Preserving Calibration Coresets for Post-Training Quantization](https://openreview.net/pdf?id=dbB7Ni8kVL)

Suppose there is room for one more bit in either of two equally large layers. You could run both versions of the model over thousands of passages to see which layer benefits more. You could also run them on a few dozen passages and get exactly the same answer. Even a sample that makes both versions look much worse than they really are will do, provided it exaggerates their mistakes by roughly the same amount. The opportunity here is to throw away most of the calibration data while preserving the difference that decides where the bit goes.

The authors call the estimated damage from a choice of quantization settings its **price**. Think of this as a prediction of how much the model’s next-token probabilities will change. If two choices have similar prices, a small error in estimating their difference can reverse the decision. A passage that causes spectacular errors under both choices may tell us less about that difference than a mundane sentence on which only one choice struggles.

PPCC tries to find a small subset, called a coreset, that gets these comparisons right. One statistic it collects is the average squared activation of each input channel. The motivation is easy to see for a single weight. An error in that weight gets multiplied by the value entering the channel. Double that input and the squared output error from the weight grows fourfold. PPCC gives more importance to matching a channel’s average squared activation when the candidate configurations differ greatly in their sensitivity to that channel. It adds passages one at a time, accounting for how far an unusually large activation could take the sample past the target.

In the paper’s first experiment, the authors could actually check which choice the full dataset preferred. They priced 32 ways of assigning three bits to eight of Llama-3.2-1B’s sixteen blocks and four bits to the other eight. With just 32 passages, PPCC recovered the winner among those candidates on the full pool of 9,646 C4 passages. That makes a compelling case for using the subset when the allocator asks the very question the authors designed it to answer. A reviewer asked how much further that success would travel.

> “How does PPCC perform when combined with **other configuration selection methods**, such as AMQ and HIGGS?”
>
> [Reviewer vftk · Follow-up](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=7Kx4oKuSWX) · Question before the extra experiments

**Three ways to decide where a bit is worth spending**

The authors took the question to a larger model. In the main 8B setup a calibration sample consists of 32 passages of 2,048 tokens each. PricePTQ compares the prices that PPCC tries to preserve. AMQ measures how much a candidate changes the original model’s predicted probabilities using Jensen–Shannon divergence. HIGGS goes about the decision differently. It adds a little noise to each layer in turn and measures the resulting change in perplexity. The larger the increase for a given amount of noise, the stronger the case for spending bits on that layer.

**Primary benchmark** · Multitask accuracy · Recover the full dataset’s preferred allocation and keep accuracy high at the same bit budget. The score averages PIQA, WiC, ARC-Challenge and HellaSwag.

**Secondary checks** · WikiText-2 perplexity and agreement with the ranking obtained from the full calibration set.

**Model and memory** · Llama-3.1-8B Base. At 3.25 bits per weight, about 3.25 GB of codes replace a nominal 16 GB at 16 bits, before overhead. Each row changes random sampling to PPCC. GPTQ builds the final model.

| Allocation rule | Perplexity ↓ | Task average ↑ |
| --- | ---: | ---: |
| PricePTQ | 14.34 → 8.71 | 60.47 → 61.88 |
| AMQ | 12.20 → 11.26 | 61.22 → 61.62 |
| HIGGS | 18.94 → 15.82 | 59.83 → 52.10 |

With HIGGS, the four-task average **fell by 7.73 percentage points**. Evaluating the new checkpoint on WikiText-2 alone would have made the switch look successful. Perplexity rewards a model for assigning more probability to the words that occur in the text, averaged on a log scale over many tokens. On a multiple-choice task the decisive event can be a small change that puts a wrong answer just ahead of the right one. The table gives no breakdown of which decisions flipped, but it shows how much the choice of evaluation would have changed the recommendation.

**Why would adding noise appear to help a layer?**

The authors found a clue in the measurements HIGGS used to make its decisions. On the PPCC passages, they report that the change in perplexity was smaller than the measurement noise for most attention layers. Imagine trying to estimate a slope from two readings whose difference is smaller than the uncertainty in the readings. Even the sign can change. HIGGS returned negative sensitivity estimates for **89 of 224 layers**, making them look as if extra noise might help. On three random samples the count ranged from 0 to 23. The resulting PPCC allocation gave two bits to 96 layers, compared with 10 to 35 under random sampling.

There is a subtlety in assigning blame. The same passages served twice, first to allocate bits and then to help GPTQ choose the actual rounded weights. For AMQ the authors separated those roles. When they used the same data to round both allocations, the allocation selected with PPCC still led by 0.75 to 1.32 points. The corresponding HIGGS comparison would be especially revealing. If the loss persisted with the rounding data held fixed, one could then repeat the sensitivity measurements on fresh passages and check whether the layers assigned two bits still looked unusually tolerant of noise. That would test the authors’ explanation for the failure directly.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=dbB7Ni8kVL) · [Three allocation methods](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=BpqbVNSjCP) · [Benchmark definitions](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=2wYe1J68WL)

#### Two corpora agree on the winner and arithmetic still reverses it

[GEMQ, ICML 2026, Table 3](https://proceedings.mlr.press/v306/deng26t.html) compares global and local allocation pipelines at two bits per expert weight on Mixtral-8×7B. After C4 calibration, GEMQ beats PMQ on C4 perplexity (10.89 versus 11.36) and WikiText-2 (6.03 versus 6.10). On GSM8K it loses 12.89% to 19.48%. Adding 128 MATH sequences to the 128 C4 sequences for calibration and fitting narrows the gap to 23.12% versus 23.84%.

**Missing control.** Compare the mixture against 256 C4 sequences. The added material changes both domain and sample count. Router fitting also differs between the two pipelines, so this comparison cannot isolate the allocation algorithm.

### [4. Block reconstruction and error propagation](post-training/04-reconstruction.md#negative-results)

#### A correction that always helps at three bits can fail at two

Fit a weight correction for the input shift created by earlier layers. In [QEP, NeurIPS 2025, Tables 1–2](https://proceedings.neurips.cc/paper_files/paper/2025/file/df2034a516cbd617a96492cc476276c9-Paper-Conference.pdf#page=8), the correction improves WikiText-2 perplexity and mean three-task accuracy in all 20 three-bit comparisons across five models and four methods. At two bits it worsens perplexity in seven of fifteen RTN, GPTQ and AWQ comparisons. QuIP improves all five, including Llama-2-7B from 65.593 to 11.972. Nearest rounding on that model goes from 17,784 to 97,153.

**Test.** Replay the same inputs through the unrounded correction and the final quantized matrix. A useful continuous repair can vanish when projected onto a coarse grid. These counts share models and tasks.

#### A repair can improve a layer and hurt the final answer

[TReQ: Refitting Output Transforms Without Requantizing Language Models](https://openreview.net/pdf?id=m6tf9gModK)

Imagine that a four-bit layer consistently adds a little of its second output channel to its first. The next layer will inherit the mistake on every token. If the second channel is still fairly accurate, there is a simple repair. Subtract a little of it from the first channel just after the multiplication. One correction coefficient can work for thousands of different inputs, and the packed weights can stay exactly where they are.

TReQ gives each group of 32 neighboring outputs a small matrix that can learn corrections of this kind. Each corrected channel can draw on any of the 32 values. That gives the repair more freedom than a scale, which can only turn one channel up or down. The authors chose 32 because the hardware could perform the extra mixing while finishing the matrix multiplication, before writing the outputs back to memory. They fit the matrices using the original model as a teacher, including targets such as the attention scores that determine how much each token draws on earlier tokens.

One way to test the repair is to take a conversation the method has never seen and record the inputs and outputs of every block in the original model. Now give each compressed block exactly the inputs its original counterpart received. Average the squared differences between the outputs. This test is unusually informative about an individual block because a failure in the first block cannot spoil the inputs to all the others.

On Qwen3-8B, TReQ reduced that error relative to WUSH in **all 36 blocks** under four-bit integer quantization (INT4). Even with MXFP4, a four-bit floating-point format in which groups of values share a scale, it improved 33 of 36 blocks. The average reductions were 32.22% and 6.61% respectively. With so many blocks improving on fresh data, it would be reasonable to expect the assembled model to make predictions closer to the teacher’s.

> “Despite lower block reconstruction MSE, MXFP4 and NVFP4 **sometimes show worse perplexity or downstream accuracy**.”
>
> [Reviewer PYqh · Official review](https://openreview.net/forum?id=m6tf9gModK&noteId=NcHm6tGza4) · On the difference between local and final error

**What changes when the blocks have to work together?**

To check that expectation, the authors compared the complete models on 32 conversations used for fitting and 32 fresh conversations from Tulu. The models saw the same token histories, so a different word generated early in a conversation could never explain a later disagreement. Inside each model, however, the compressed blocks now had to work with the outputs of their compressed predecessors. The table shows the change in disagreement with the teacher when moving from the full WUSH recipe to the full TReQ recipe, with Qwen3’s thinking mode disabled.

**Primary benchmark** · Output fidelity · Bring predictions closer to the original model. KL divergence measures how much the two models’ probabilities differ. Lower is better.

**Secondary checks** · WikiText-2 perplexity, task scores on MATH, MMLU, IFEval, HumanEval and HellaSwag, and the added time to process a prompt.

**Model and memory** · Qwen3-8B with four-bit activations and weights. The output maps use extra FP32 storage. Each comparison is against WUSH in the same number format.

| Change in divergence | Fitting conversations | New conversations |
| --- | ---: | ---: |
| INT4 | 32.58% lower | 36.53% lower |
| MXFP4 | 11.99% higher | 12.97% higher |

On new conversations INT4 divergence fell from 0.20716 to 0.13149. MXFP4 started much closer to the teacher, at 0.02527, and moved away to 0.02855. That distinction matters when choosing a model. Even after getting worse, MXFP4 was still closer to the teacher than the improved INT4 model. The negative result concerns the decision to apply TReQ within MXFP4.

The fitting column helps rule out a tempting explanation. If the maps had merely memorized their conversations, one might expect a benefit there that vanished on new text. For MXFP4, disagreement with the teacher increased even on familiar conversations. Consider a block that gets hundreds of output coordinates a little closer to the teacher while disturbing one direction that determines which prior token receives attention. Squared error could fall while the next block starts retrieving the wrong information. The experiments leave open whether this particular mechanism explains the observed reversal.

**What happens if the checkpoint is already built?**

The comparison above changes several things at once. During construction, TReQ can change the input transformations and round the weights again. Only after construction does the advertised ability to refit the output maps with frozen codes and scales apply. In a separate experiment, the authors started with one fixed Ministral-3-8B INT4 WUSH checkpoint. Leaving the output map at the identity gave 53.38% on MMLU. Fitting one scale per channel brought that to 55.60%. Allowing all 32 channels to mix reached 55.93%. Most of the observed accuracy gain was already available from scaling, although mixing did reduce held-out divergence further, from 0.38533 to 0.37289.

The distinction has a practical cost. With the added output maps the stored checkpoint grew from 4.110 to 4.230 bits per weight including scales and transforms. The 61.79% MMLU score for full TReQ came from rebuilding the model, with storage of 4.356 bits per weight. Someone with the original WUSH checkpoint who can afford only a refit should look to the 55.93% result.

A stronger starting checkpoint made the limit especially clear. The authors froze a four-bit FlatQuant version of Ministral and fitted additional output maps to reduce block error. On 32 independent conversations the mean per-layer squared error fell **7.28%**. Final divergence went from 0.04908 to 0.04972, and accuracy over 14,042 MMLU questions went from 74.23% to 74.29%. Neither endpoint showed a statistically detectable improvement. A validation procedure that evaluated only the individual layers on fresh text would have approved this repair. Running those same conversations through the assembled model gave no evidence that the extra computation bought better predictions.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=m6tf9gModK) · [Format comparison](https://openreview.net/forum?id=m6tf9gModK&noteId=kmCpcxvuzT) · [FlatQuant follow-up](https://openreview.net/forum?id=m6tf9gModK&noteId=rQ9My1BxYt) · [Fixed-checkpoint cost](https://openreview.net/forum?id=m6tf9gModK&noteId=5cNyw6SmTJ)

#### A better layer fit can hurt predictions on the very same text

[When Lower Reconstruction Loss Hurts: Distributionally Robust Refinement for Low-Bit LLM Quantization](https://openreview.net/pdf?id=Loi7z1kAY2)

One of the cheapest ways to improve a three-bit model would be to find a better arrangement of the eight values it already has. Suppose two inputs to a layer usually rise and fall together. Rounding both of their weights upward might add too much to the output every time those inputs are large. Rounding one weight down instead could cancel much of the error. A search over such changes can continue long after the first pass of quantization, and the resulting model would take exactly the same space to store.

There is a convenient way to decide whether to accept an edit. Run a batch of text through the original layer, save its outputs, and ask which set of codes comes closest to reproducing them. This is the layer reconstruction loss, usually measured by summing squared differences. You can try many edits without running the rest of the language model. If the winner subsequently struggles on an unfamiliar task, it is natural to wonder whether the batch of text was representative.

Figure 1a makes that explanation hard to sustain on its own. The authors started with a three-bit AWQ version of Llama-3.2-1B-Instruct. They picked one linear layer, changed its integer codes while keeping the scales, zero points and every other layer fixed, and evaluated the edited model on the very WikiText-2 passages used to choose the edit. Sixteen layers and two calibration samples gave 32 such comparisons. In **18 of the 32**, the edited layer came closer to the original layer’s output while the model became worse at predicting the words in those passages.

> “Figure 1(a), however, shows worsening model PPL **even on the same calibration examples**.”
>
> [Reviewer Qff3 · Official review](https://openreview.net/forum?id=Loi7z1kAY2&noteId=xRLHlCvefG) · On testing the same text

Here is how that can happen with just two output coordinates. Suppose the original rounding errors are 2 and 0. An edit changes them to 0 and 1, cutting the sum of squared errors from 4 to 1. Now suppose that the next layer uses the first coordinate once and the second with a multiplier of five. The error in that calculation has grown from 2 to 5. Every input in the experiment can stay exactly the same. The missing information is how the rest of the model uses the directions in which the errors occur.

The authors also tried fresh text. For each of the model’s 112 linear layers they found the best individual code change in each row of the weight matrix, ranked those changes by the reduction in reconstruction loss, and applied progressively larger fractions of the list. This yielded five versions of each layer, each tested separately in the original quantized model. All 560 versions improved the local fit. On held-out WikiText-2, **413 of 560** increased perplexity for AWQ. Repeating the experiment with GPTQ gave 264 of 560. These counts include five related edits to each layer, so they describe the behavior of this search quite specifically. They would be poor estimates of the odds that an arbitrary edit to another model will fail.

**Which local mistakes are worth avoiding?**

Return to the two inputs that usually move together. Two large weight errors with opposite signs may cancel almost perfectly while the inputs agree. On the rare occasion that one rises and the other falls, the errors add. There may be so few such examples in a calibration batch that the average reconstruction loss barely registers the risk.

DRQ asks how bad the reconstruction could get if the inputs varied a little more along the direction where the weight errors would do the most damage. It gives particular protection to directions that had little variation in the calibration data. A candidate with a slightly worse average fit can then win if it avoids a large error concentrated in one direction. The search still has no direct knowledge of the next layer’s multiplier of five in our example. It is a way to guard against one source of large errors, and its effect on the final model needs an independent test.

In a follow-up, the authors let each rule choose among the same five candidate edits per layer. They measured the change in the model’s average negative log probability of the actual next token, a quantity that increases whenever perplexity increases. Across the two quantizers and three sets of text, the reconstruction rule made that measure worse in five of six comparisons. The one small improvement was on AWQ’s own calibration text. DRQ improved all six averages, though by less than 0.001 natural log units per token in each case. Those measurements came from changing one layer at a time.

**From one edited layer to a complete model**

The more consequential test was to refine entire checkpoints. For each of five seeds the authors held the starting weights, grid, sampled inputs, search budget and reconstruction tolerance fixed across objectives. The DRQ row uses the same two settings throughout, so its results do not depend on picking a separate winner for each column.

**Primary benchmark** · Multitask accuracy · Improve the mean accuracy across PIQA, HellaSwag, MMLU, BoolQ, ARC-Challenge, ARC-Easy and WinoGrande at fixed precision.

**Secondary checks** · Perplexity on WikiText-2 and C4. The local reconstruction loss measures only the layer being edited. PPL is shorthand for perplexity.

**Model and memory** · Llama-3.2-3B-Instruct and Llama-3.1-8B-Instruct. Three-bit weights imply roughly 1.13 GB and 3 GB of codes before overhead. The comparison fixes the weight grid and uses 16-bit activations.

| Seven-task mean ↑ | 3B GPTQ | 3B AWQ | 8B GPTQ |
| --- | ---: | ---: | ---: |
| Before refinement | 55.83 | 61.69 | 68.46 |
| Layer error only | 55.65 | 61.39 | 68.36 |
| DRQ, fixed settings | 59.03 | 62.29 | 69.16 |

The losses from ordinary refinement are small, from 0.10 to 0.30 percentage points, and some measures improve. On the 3B GPTQ model, for example, C4 perplexity fell from 30.34 to 25.71 while WikiText-2 perplexity rose from 15.74 to 15.90 and accuracy slipped from 55.83% to 55.65%. Further search clearly had the power to change the model. Whether it helped depended on where the authors looked.

On that same checkpoint, adding a simple penalty on the sum of all squared weight errors brought accuracy to 56.63%. Penalizing the single worst direction, with the same allowance for changes in every input direction, reached 57.63%. Giving more protection to directions weakly represented in calibration reached 59.03%. A useful reason to run those intermediate comparisons is that almost any penalty might discourage the search from pushing a fortunate cancellation too far. Here there was a further gain from considering which cancellation was most fragile.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=Loi7z1kAY2) · [Figure 1](https://openreview.net/pdf?id=Loi7z1kAY2) · [Full models, Table Q1](https://openreview.net/forum?id=Loi7z1kAY2&noteId=PDR31367YH) · [Same-text follow-up](https://openreview.net/forum?id=Loi7z1kAY2&noteId=VPDY17IYgY)

### [5. Low-rank error compensation](post-training/05-compensation.md#negative-results)

#### A low-rank side matrix can lose on both rate and quality

Reconstructing the residual should recover information missing from four-bit weights. In [LQER, ICML 2024, Tables 2–3](https://proceedings.mlr.press/v235/zhang24j.html), a scaled low-rank correction improves W4A8 LLaMA-7B from 6.17 to 5.89 perplexity against plain MXINT. But in the separate weight-only comparison across nine models, L²QER-INT costs 4.3 average weight bits for a mean perplexity penalty of 0.11. AWQ costs 4.1 for a penalty of 0.09. The paper’s arithmetic circuit area estimate favors L²QER-INT.

**Decision.** Price the side matrix against spending those bytes on the base grid. Measure the actual target device. The reported area estimates describe processing elements, so they cannot establish GPU latency.

#### What must a repair layer be able to see?

[ResCom: Activation Residual Compensation for Large Language Model Quantization](https://openreview.net/pdf?id=KzeQR3Rqgi)

A four-bit matrix multiplication has just finished. Its inputs have already been rounded, so it would be convenient to reuse them for a small correction on the side. If the model makes a recurring mistake, we might learn to predict it from the rounded values during calibration and then subtract it each time the model runs. The difficulty is deciding how late in the calculation the correction can still get the information it needs.

Take a grid on which 0.8 and 1.2 both round to 1. Suppose the weight multiplying that input is 5. The rounded calculation gives 5 in both cases, but the two desired results are 4 and 6. One token needs a correction of −1 and the other needs +1. If everything else the correction sees is identical, even an arbitrarily large network must give the same answer for both. It could learn a useful average if, say, 0.8 was much more common. It could also use clues in other channels. What it cannot do is recover the missing distinction from the shared value of 1.

Just before the original activation is discarded, both numbers are available. Subtracting the rounded value from the original gives −0.2 or +0.2. This difference is the **rounding residual**. Multiplying it by 5 gives exactly the missing contribution to the output. The residual changes with every token, so we have to collect it when we process that token. Looking at a million examples during calibration cannot tell us which side of 1 the next input will land on.

For a whole layer, the exact version of this trick would require another multiplication by the full weight matrix. ResCom tries to get by with two much smaller multiplications. The first reduces the residual vector to 32 numbers. The second expands those numbers into a correction for every output channel. This is what rank 32 buys here. Thousands of output corrections can vary from token to token, but all have to be built from the same 32 numbers.

The authors fit those two matrices on 128 WikiText-2 windows of 2,048 tokens each. To get a target for the fit, they apply the same frozen SERQ layer to the original and rounded inputs and take the difference. Holding the weights fixed isolates the part of the error due to activation rounding. The fit can then reserve space for a small residual that the layer amplifies strongly, even if other residuals are larger at the input.

The most revealing experiment kept the target, fitting rule and rank fixed at the query, key, value and output projections in attention. The authors refitted the correction three times, changing only what it could observe at inference.

**Primary benchmark** · Perplexity · Recover next-token quality on WikiText-2 after both weights and activations have been compressed. Lower perplexity is better.

**Secondary checks** · Generalization to C4, MMLU knowledge and GSM8K arithmetic, along with the storage cost of the repair.

**Model and memory** · Llama-3-8B with four-bit weights and activations. The authors changed the input to the same rank-32 repair branch, keeping its capacity and location fixed.

| Input to the repair | WikiText-2 perplexity ↓ |
| --- | ---: |
| No repair | 7.7077 |
| Rounded activation | 8.327 |
| Original activation | 7.242 |
| Difference lost to rounding | 7.147 |

Feeding the repair only the rounded input made the model **worse than leaving it alone**. That outcome goes beyond what the rounding example proves. Failing to recover a distinction might simply have left perplexity unchanged. Here even increasing the rank from 8 to 256 took the rounded-input result from 8.210 to 8.417, while the residual-based result improved from 7.203 to 7.085. The same ordering held on Mistral-7B at rank 32, though the differences were smaller. Its perplexity started at 5.663, rose to 5.787 with the rounded input and fell to 5.617 with the residual.

The original, unrounded input is an important control. On Llama at rank 32 it recovered about **83% of the perplexity reduction** achieved by the residual. Why might the residual still help? In our example the desired correction climbs toward zero as the input approaches 1 from below, then becomes positive above 1. At the next rounding boundary it jumps back down. A linear map of the original input cannot trace that repeated rise and jump. Subtracting the rounded value performs that nonlinear step before the small matrices ever see the data.

**How should the model spend the extra memory?**

A simpler repair can keep the residuals of a few individual channels and restore their contributions directly. A good candidate is a channel that both loses a lot to rounding and has large weights connecting it to the outputs. The authors ranked channels by multiplying those two quantities in squared units. A reviewer noticed that this approach had already edged out the learned rank-32 matrices in the paper.

> “The evidence therefore supports **the usefulness of residual information** more strongly than the additional value of the particular low-rank construction”
>
> [Reviewer wXch · Official review](https://openreview.net/forum?id=KzeQR3Rqgi&noteId=AZypvE58sO) · On what the repair branch learns

The authors went back to the storage calculation. Their original comparison counted coefficients, overlooking the fact that a list of selected channels has to store the channel numbers too. After charging for those indices, the channel repair came within 56 bytes of the **105.25 MiB** used by the FP32 rank-32 repair. Its perplexity was 7.1366, compared with 7.1465 for the learned matrices. The difference was statistically inconclusive. Four ways of fitting the matrices, including versions that omitted centering or the penalty on large coefficients, also landed within 0.007 perplexity of each other.

The authors narrowed their claim accordingly. There is good evidence here for taking the residual while it is available. Whether to combine it into 32 learned quantities or keep selected channels is still an engineering choice. The matrices have a predictable size and need no channel indices. Both designs need access to values that an implementation optimized for low-bit multiplication might otherwise discard immediately. The storage comparison alone cannot tell us how much time moving those values will cost.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=KzeQR3Rqgi) · [Input comparison](https://openreview.net/forum?id=KzeQR3Rqgi&noteId=0vOFRsFNWw) · [Equal storage](https://openreview.net/forum?id=KzeQR3Rqgi&noteId=4LeE7cxbKi)

### [6. Rotations and equivalent transformations](post-training/06-rotations.md#negative-results)

#### The rotation that wins at 8B loses all three comparisons at 70B

[ResQ, ICML 2025, Tables 1 and 9](https://proceedings.mlr.press/v267/saxena25b.html) compares SpinQuant’s learned rotations with QuaRot’s fixed rotations using GPTQ and four-bit weights, activations and KV states. On Llama-3-8B, switching to SpinQuant lowers WikiText perplexity from 7.8 to 7.4 and raises zero-shot MMLU from 53.2 to 56.2. At 70B, perplexity rises from 5.7 to 6.2, MMLU drops from 65.3 to 59.4 and the commonsense mean falls from 67.6 to 65.7 after improving at 8B.

**Test.** The 8B cost rises from 17 to 101 A100 GPU-minutes. Before extrapolating that investment, rerun both rotations with identical calibration and quantization code at the target size. The published comparison changes complete pipelines.

#### A small rotation cannot move energy outside its block

Rotating 32 channels at a time is cheaper than mixing the full width. In [PeRQ, ICML 2026, Tables 1–2](https://proceedings.mlr.press/v306/sanjeet26a.html), MR-GPTQ/BRQ on Llama-3-8B reaches WikiText-2 perplexity 7.4 and a five-task mean of 63.4 in MXFP4. With INT4 the same approach gives approximately 7,000 and 35.1. Learning block rotations with BRQ-Spin still gives about 5,000 and 34.8 in INT4.

**Diagnostic.** An orthogonal transformation preserves the squared norm within each block. If a few blocks carry most of the energy, training longer within those boundaries cannot redistribute it. Compare a fixed channel permutation before rotation with an equally expensive learned rotation, keeping the number format fixed.

### [7. Vector and additive quantization](post-training/07-vectors.md#negative-results)

#### A two-bit checkpoint decodes more slowly than FP16

If decoding is limited by reading weights, a smaller file should generate more tokens per second. In [QuIP#, ICML 2024, §6.3 and Table 6](https://proceedings.mlr.press/v235/tseng24a.html), Llama-2-7B on an RTX 4090 generates 33.1 tokens/s in FP16, 20.6 with the tested two-bit AQLM implementation and 106.3 with two-bit QuIP#. The authors point to irregular reads from a 1 MiB codebook per layer that exceeds L1 capacity.

**Control.** Time the same complete generation loop, including decoding the indices. [AQLM, ICML 2024, Table 5](https://proceedings.mlr.press/v235/egiazarian24a.html) reports a speedup on a single gate projection on an RTX 3090. Both observations can hold. Kernel scope, device and implementation matter.

#### A dictionary with 64 times as many entries loses all five tasks

At about one stored bit per weight on Llama-2-7B, [PV-Tuning, NeurIPS 2024, Appendix M, Table 10](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=32) compares 14-bit indices over 16 weights with 8-bit indices over eight weights. Switching to the smaller dictionary cuts WikiText-2 perplexity from 8.28 to 7.62 and C4 from 10.37 to 9.73. All five individual zero-shot scores rise.

**Calculation.** Over sixteen weights the smaller dictionary permits 256 × 256 index pairs, versus 16,384 joint choices. The latter can encode cross-group structure. Measure which benefit survives matched file size and fitting time. The five appendix scores average 50.21% for the larger dictionary, while the main table prints 50.66%.

### [8. Mixed precision and sparse exceptions](post-training/08-mixed-precision.md#negative-results)

#### Extra dimensions can spend the savings from a lower bit width

Pad with zeros before rotating to distribute outliers over more coordinates. For a width of 4,096, the payload of a three-bit vector catches a four-bit vector after roughly 1,365 extra coordinates. In [Gradual Binary Search and Dimension Expansion, preprint, Figure 2 and Table 1](https://arxiv.org/pdf/2504.13989#page=8), the three-bit Llama-3-8B curve is around 52% near that threshold. Even at 2,036 extra dimensions it reaches only about 55.5%. Ordinary four-bit QuaRot scores 59.97% and four-bit GBS scores 65.71%.

**Test.** The curve readings are approximate and the cutoff counts bits. Time packed kernels at matched quality before assuming expansion saves bandwidth. Padding, scales and the extra arithmetic can move the practical limit.

#### Remembering the first three digits can still lose the answer

[Quantize, Evict, or Both? When Mixed KV-Cache Allocation Pays, and Why its Distortion Proxy Misleads](https://openreview.net/pdf?id=M33a4XnrZE)

The model was asked for 4929054. It answered 492. On another prompt it was asked for 9465170 and answered 946. When the target was 6022964 it got as far as 602296. These examples from the paper are worth staring at for a moment. Why would a model that had lost its place in a document of 128,000 tokens keep getting the beginnings of the numbers exactly right?

On this model a string of digits breaks into groups of up to three. The first number becomes 492, then 905, then 4. Getting as far as 492 means the answer stops at the first token boundary. Getting as far as 602296 means it stops at the second. A score that records only whether the whole answer was right would put both mistakes in the same column as copying the number from a completely different record.

**Why let the model spend a different number of bits on every token?**

Consider the choice facing someone who needs to fit a long document into a small attention cache. One option is to keep every position and store an imprecise key for each. Another is to discard most positions and keep good keys for the survivors. Either choice can look wasteful. If the document repeats the same disclaimer a hundred times, perhaps we can afford to forget most of it. If one sentence contains the only copy of an account number, perhaps its keys deserve more precision than we can afford to give the rest of the text.

SIEVE tries to make that decision at the level of an individual token. Giving a token zero bits amounts to dropping it. Giving it a few bits keeps an approximate key. Spending more can preserve a key whose distortion would change what a later query reads. The method can also choose different strategies for different attention heads. For example, a head that spreads its attention over many positions may benefit from keeping all of them. A head that repeatedly concentrates on a handful of places has more to gain from a mixed allocation.

To judge whether the allocation was good, we can compare what each attention head returns with what it would have returned from the intact cache. This is a serious attempt to measure the effect on the computation. It goes beyond comparing two arrays of stored numbers. An error in a key matters here to the extent that it changes the mixture of values the model actually uses.

**Primary benchmark** · Long context · In this part of the paper the model has to recover planted facts and track variables across a long prompt. The paper also studies how accurately individual attention heads reproduce their outputs.

**Secondary checks** · Compare the error in attention outputs with the final answers. Count incomplete identifiers separately from cases where the model retrieved the wrong item.

**Model and memory** · Llama-3.1-8B at 128K context. The table allows two bits per key element on average. Values, the last 32 prompt tokens and generated tokens stay uncompressed. Each method can require different amounts of extra storage for scales and indices.

| How keys are stored | Output error ↓ | Retrieval score ↑ |
| --- | ---: | ---: |
| Dense TurboQuant-MSE | 0.706 | 0.942 |
| OBCache-K with Ada-KV | 0.182 | 0.762 |
| SIEVE with routing | 0.094 | 0.442 |

The first and last rows almost look as though someone has exchanged a pair of columns. The dense method keeps every position. Its head-output error is more than seven times SIEVE’s, yet its retrieval score is half a point higher on a scale that tops out at one. The middle row matters too. A method that discards many positions still scores substantially better than SIEVE. Simply counting how many positions were kept would leave that comparison unexplained.

At this length the router assigned 99% of the model’s key–value heads to the mixed strategy. Given the measured head errors, it is easy to understand why. Suppose the key for the middle three digits of an identifier matters intensely during one step of an answer and barely matters anywhere else. Losing that key can make an almost invisible contribution to an average over heads and steps. For the person who needed all seven digits, it spoils the entire answer.

> “Token-level allocation can lead to **truncated multi-token answers**, which can be partially mitigated by smoothing token importance scores over neighboring positions.”
>
> [Reviewer hRRP · Official review](https://openreview.net/forum?id=M33a4XnrZE&noteId=VMo5QvM9b5) · On losing part of an answer

**What the wrong answers tell us**

The authors went back to 80 answers from the single-key and multi-key tasks. They pooled the two-bit and three-bit budgets for this part of the analysis. In **36% of SIEVE’s answers**, the first three digits were right but the complete number was wrong. That definition includes answers with a wrong ending. A stricter count that requires the output to be an exact, unfinished prefix still gives 23%. The dense method had no errors of the broader kind in this sample.

Now consider the other way to fail. The model can copy a perfectly good number that belongs to another entry. SIEVE did that on 4% of these examples. Several methods that discard positions did it much more often, even though they rarely truncated a number. Two systems can therefore earn similar exact-match scores while needing quite different repairs. One needs to distinguish the right entry from the other entries. The other has often located enough of the right entry to start copying it.

The paper points out a small implementation detail shared by the eviction methods that beat SIEVE here. Before they decide which positions to retain, they combine scores over seven neighboring positions. Imagine that 492 gets a high score and 905 gets a low one. If a position can inherit the maximum score in its neighborhood, the first token can protect the second. Scoring them independently affords the second token no such protection.

The authors tried pooling the scores before running the same mixed allocator. On Llama at 8K the fraction of truncated answers fell from 39% to 9%. At 32K it fell from 44% to 11%. That is unusually useful evidence because the proposed explanation predicts a particular kind of mistake should disappear, and the experiment counts exactly that mistake. The paper leaves the corresponding 128K test open. The shorter experiments used the mixed allocator directly, so their percentages also need to be kept separate from the routed 128K result above.

There is a cost to protecting neighbors indiscriminately. Two adjacent short records can lend each other high scores even when they refer to different things. A revealing next experiment would put the same identifiers first in widely spaced prose and then in consecutive rows of a table. Compare the authors’ seven-position rule with protecting only tokens in the same identifier, and with keeping every position at low precision. Count incomplete copies and wrong entries separately. If the boundary of the identifier matters, the two protection rules should diverge most sharply on the crowded table. Include the bytes needed to store those boundaries in the comparison.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=M33a4XnrZE) · [Finding F6 and Table 9](https://openreview.net/pdf?id=M33a4XnrZE)

### [9. Binary and ternary post-training quantization](post-training/09-binary.md#negative-results)

#### The closest imitation finished last in arithmetic

[Towards Dense Capability Recovery of Ternary Quantized LLMs](https://openreview.net/pdf?id=2j2PCoIKdi)

Imagine having to pick one of four compressed models for a long run of reinforcement learning. All four started from the same capable language model. You have already spent billions of tokens teaching each one to imitate it. Taking the student that most closely matches the teacher’s predictions seems like a way to protect everything the teacher knew, including skills you have no benchmark for.

Here the students have an unusually tight constraint. In a group of 128 weights, every weight must be zero or one of two values of equal magnitude and opposite sign. A rounding rule has to decide which weights survive and how large the survivors should be.

AbsMean sets their magnitude to the average absolute weight across the group. Ternary Weight Networks, or TWN, averages only the weights it keeps, using their absolute values. Energy chooses a magnitude that preserves the group’s sum of squared weights. Energy-OPT aims to retain 98% of that sum while setting about 45% of the weights to zero. Each choice changes which signals pass through the network.

**Primary benchmark** · Reasoning · Recover correct answers after converting an existing model to ternary weights. The controlled comparison uses GSM8K arithmetic accuracy after 400,000 updates.

**Secondary checks** · KL divergence measures how closely the student matches the teacher’s probabilities on fixed text. Lower is better. The authors also report next-token agreement and later test broader math and code skills.

**Model and memory** · Qwen3-1.7B before reinforcement learning. At two bits per weight, the codes take about 0.43 GB before metadata. The comparison used one training seed and three decoding seeds.

The four students saw the same text in the same order, about six billion tokens apiece. The teacher was the original Qwen3-1.7B model, frozen in BF16. The students kept higher-precision weights for the optimizer to update, then rounded them again for each forward pass. So a rule that looks attractive on day one also shapes which changes the model can express throughout training.

At each position in a worked response, the teacher supplies a probability for every token in the vocabulary. Training used Jensen–Shannon divergence to bring the student’s probabilities closer to the teacher’s. The authors tracked progress with a related measure, KL divergence, on just over a million held-out response tokens. At the start Energy-OPT led with a KL of 10.17 and AbsMean trailed with 14.81. After training, all four students agreed with the teacher’s first choice on roughly 76% of tokens.

| Rounding rule | Final KL ↓ | GSM8K ↑ |
| --- | ---: | ---: |
| Energy | 0.6345 | 47.01% |
| Energy-OPT | 0.6288 | 41.02% |
| AbsMean | 0.6700 | 47.81% |
| TWN | 0.6360 | 43.37% |

> “Energy-OPT reaches **the lowest final KL (0.6288) but the lowest GSM8K (41.02)**”
>
> [Reviewer 3aD6 · Official review](https://openreview.net/forum?id=2j2PCoIKdi&noteId=mAB6n5HuGu) · On the final arithmetic test

AbsMean finished **6.79 points ahead of Energy-OPT on arithmetic**. Give two students the same worked solution one line at a time and ask them to predict the next line. Every time you reveal a line, you put both students back on the correct path. Ask each to solve the problem alone and a single choice to multiply where the solution divides can determine every line that follows.

That distinction between fixed text and the student’s own generation is the authors’ proposed explanation. They did not trace the score difference to particular early mistakes. Three decoding seeds tell us something about variation when sampling answers from each finished model. A fresh training run could still change the ordering.

**Why the authors chose the runner-up**

The authors took Energy forward, even though AbsMean had the best arithmetic score. Their next stage repeatedly exported weights to the machines that generate training answers. Apply Energy again to a group it has already rounded and the values stay the same. With AbsMean, if half the entries are zero and the others have magnitude one, a fresh average over the group is only one half. Rounding that already exported group again can shrink the surviving weights.

Energy also took about 408 H100 GPU-hours for the matched run, versus 563 for Energy-OPT. The cost, the behavior on repeated export and the arithmetic score each give a reason to question the choice suggested by KL alone. The study did not carry all four rules through reinforcement learning, so it leaves open which one would ultimately produce the strongest model.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=2j2PCoIKdi) · [Tables 1, 7 and 8](https://openreview.net/pdf?id=2j2PCoIKdi) · [Authors’ explanation](https://openreview.net/forum?id=2j2PCoIKdi&noteId=QNejq5WzAC) · [Training and decoding seeds](https://openreview.net/forum?id=2j2PCoIKdi&noteId=TcJO5e8LMR)

### [10. Quantizing attention scores and probabilities](post-training/10-attention.md#negative-results)

#### Faster four-bit multiplication can slow down attention

Quantize attention probabilities as they are produced and use an NVFP4 matrix product with the values. In [Attn-QAT, ICML 2026, Appendix B.2, Table 6](https://proceedings.mlr.press/v306/zhang26eq.html), this takes 0.027 ms against 0.041 ms for BF16 at 1,024 tokens and 16 heads on B200. It loses in all five reported configurations at 4K or longer. At 32K, batch one, 24 heads and width 128, the operation takes 27.053 ms against 22.617 ms.

**Control.** Benchmark probability conversion and multiplication together. Vary length at fixed head count and tile shape. The table changes several dimensions and cannot locate a universal crossover. Full attention can still benefit from lowering the precision of queries and keys alone.

### [11. KV-cache quantization](post-training/11-cache.md#negative-results)

#### A learned eviction policy forgets one fact while tracking variables better

[Inference-Time Hyper-Scaling, NeurIPS 2025, Table 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/0d781fa5f639bf2caf728a68e9678362-Paper-Conference.pdf#page=20) adapts Llama-3.2-1B-Instruct at 4K context. With fourfold compression and a 16-token delay, DMS retrieves a planted fact at 96.8% versus the original 96.4%. At 8K it gets 12.2% versus 97.2%. Yet its 8K variable-tracking score beats the original 57.2 to 41.2. Twofold DMS still retrieves at 99.4% there.

**Test.** Vary compression and length independently. Pair questions that require one exact memory with questions whose state can be updated repeatedly. An average over those tasks could hide the first context length where recall becomes unreliable.

#### How long does a 32-token preview help?

[TraceKV: Signed Error Feedback for KV-Cache Quantization](https://openreview.net/pdf?id=qSAFcuWbeQ)

Two rounding errors can nearly disappear when a model reads them together. Suppose two words in a prompt contribute to the same component of an attention output. Rounding each value to its nearest level might push the output up by 0.1 twice. If the second word has another legal rounding choice that pushes it down by 0.12, taking the larger individual error leaves a combined error of only 0.02. To make that choice you need some idea of how much attention each word will get when the model starts answering.

That information usually arrives too late. A model stores a key and a value for each prompt token so it can refer back to the prompt without processing it again. Each new question the model asks of this cache determines how strongly it will weight the individual values. Compress the cache before the first word of the answer and you have to guess which values will matter together.

TraceKV gets a preview by letting the original BF16 model begin the answer. It records the next-token probabilities along this short draft, compresses the prompt cache in the usual way, then replays the same words through the model with the compressed cache. At each step it can measure how much the probability distribution changed. The measure is KL divergence. Zero means the two distributions agree exactly.

Working backward through the replay gives a gradient for each cached value, an estimate of how a small change to that value would affect the divergence. TraceKV keeps track of whether the estimated effects of rounding point in the same direction or cancel. It can feed some of the error left by one token into the rounding decision for another. Finally it replays complete candidate caches to see which one actually preserves the draft’s predictions best. The winner uses the same storage format as the ordinary quantizer. The draft, gradients and other candidates can all be discarded.

**How long does the draft predict what matters?**

Suppose the ordinary cache accumulates ten units of divergence over the first 32 tokens and ten more over the next 32. A fitted cache that scores five on the first stretch and ten on the second would still look 25% better at token 64. Every bit of that lead came from the words used to choose it.

> “Although the paper evaluates beyond the selection horizon, cumulative KL ratios **do not isolate improvements on subsequent tokens**.”
>
> [Reviewer jx5E · Official review](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=5GKqf8YV1q) · On measuring later tokens separately

**Primary benchmark** · Output fidelity · Keep the compressed model’s predictions close to the original. The first generation test measures how long the answers match exactly. A second test makes answer correctness primary.

**Secondary checks** · Check MATH-500 and HumanEval answers, time to first token and peak memory. The reviewer asks what happens after the draft ends.

**Model and memory** · Qwen3-4B and DeepSeek-R1-Distill-Llama-8B. The paper uses KVarN with four-bit keys and two-bit values. The follow-up used 24 math prompts per model and the first 32 tokens to choose the cache.

In response, the authors used tokens 1–32 for fitting and selection, then began counting again at token 33 and again at token 65. Both compressed models saw the same reference words from the BF16 model throughout. Otherwise, one different word could send them down entirely different paths and make the later probabilities hard to compare. The table gives the percentage changes implied by the geometric mean of the divergence ratios against ordinary KVarN.

| Change in divergence | Tokens 33–64 | Tokens 65–128 |
| --- | ---: | ---: |
| Qwen3-4B | 32.0% lower | 4.8% higher |
| DeepSeek 8B | 14.2% lower | 0.2% lower |

On both models the benefit carried over into the next 32 tokens. By the following stretch, DeepSeek was almost even and Qwen had a small disadvantage. With 24 prompts per model, the experiment gives little basis for picking a precise token at which to stop trusting the draft. It does show why a lower cumulative score at token 128 can coexist with worse predictions over the last half of that span.

**A correct answer can take a different path**

In the paper’s first generation study, the authors let the models choose their own words. They counted how many tokens matched the original answer before the first disagreement, stopping at 1,024. Across 74 math and coding prompts run on both models, TraceKV extended that opening run by an average of 14.4 tokens. A change from ‘first’ to ‘next’ could end a match just as decisively as a wrong digit.

The second study made mathematical correctness the main test. On 100 fresh problems evaluated with both models, the gain was 2.5 percentage points and missed the prespecified statistical threshold (p = 0.53). In a separate follow-up on all of MATH-500, Qwen rose from 65.0% to 67.2% and DeepSeek from 72.2% to 74.0%. That amounts to **11 more correct answers for Qwen and 9 for DeepSeek**. An early decision about which equation to solve could affect the entire solution. These totals alone cannot tell us which early decisions changed.

The timing experiment puts a price on the preview. In the authors’ batch-one simulation on an RTX 6000D, a 1,024-token prompt on Qwen raised peak memory from 8.28 to 9.66 GiB with TraceKV. Time to first token rose from 0.38 to 6.10 seconds. Generating 512 tokens took 14.77 seconds in total, up from 9.06. Almost the entire difference was already there before the answer began.

After that point the controller is gone. Newly completed blocks of 128 tokens are quantized independently. Long answers spread the preparation cost over many tokens, precisely where the draft gives the weakest evidence about later predictions. For a service willing to spend those extra seconds, the question is how often protecting the opening steps saves a solution that would otherwise go wrong.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=qSAFcuWbeQ) · [Token windows and timing](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=vsKEdnEDKt) · [MATH-500](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=uCAN8CXhg9)

### [12. Mixture-of-experts quantization](post-training/12-experts.md#negative-results)

#### More bit widths improve the objective while task accuracy falls

At 1.5 average expert bits on Mixtral-8×7B, [GEMQ, ICML 2026, Tables 17–18](https://proceedings.mlr.press/v306/deng26t.html) lets the solver add zero and four to the original choices of one, two or three bits. Its objective falls from 0.0353 to 0.0308 and C4 perplexity improves from 19.42 to 16.85. WikiText-2 worsens from 8.81 to 9.65 and the seven-task mean slips from 49.80 to 49.35. A separate per-layer minimum with the original choices raises the mean to 53.42.

**Missing comparison.** Try the wider choices with the same minimum. Log routes where every selected expert receives at most one bit. That tests whether coverage explains the advantage of restricting the search.

#### Reading fewer bits still requires storing the extra ones

[IncMoE: Active-Path Precision Increment for Calibration-Free Mixture-of-Expert Quantization](https://openreview.net/pdf?id=DIQey66k9W)

A token moving through Mixtral selects two of the eight experts in each mixture layer. Sometimes the router gives one expert nearly all the weight. If that expert is about to dominate the answer, why spend just as many bits reading the other one? On the next token their roles might reverse. A fixed assignment has to live with both decisions.

IncMoE stores each expert weight as an eight-bit integer split into four ordered two-bit pieces. The first piece gives a rough value. Each additional piece refines it. A group of nearby weights, called a tile, gets the same number of pieces. Reading six bits for one tile and two for another equally large tile costs the same weight payload as reading four bits for each.

Before serving, the method inspects the weights and ranks the possible refinements. During generation, the router’s scores help decide where to spend them. The scheduler applies this rule to the gate, up and down projections inside the active experts. Attention, token embeddings and the router itself keep their original precision. A four-bit target therefore specifies an average over the expert weights used by a token. The service has to keep the later pieces available in case the next token needs them.

**Primary benchmark** · Serving efficiency · Preserve WikiText perplexity and task performance at a fixed average number of bits read, with one stored copy that can switch precision without calibration.

**Secondary checks** · Decode latency and resident bytes. The task mean combines BoolQ, MMLU, HellaSwag, GSM8K, TruthfulQA and MBPP.

**Model and memory** · Mixtral-8×7B. IncMoE’s expert representation occupies 44.46 GiB including eight-bit data, metadata and priorities. Three separate four-, six- and eight-bit versions would take 95.98 GiB.

**Two ways to spend four bits**

First take away the scheduler. Give every active tile the first four bits of its existing eight-bit integer. The authors kept the integers, scales, zero points and tile layout identical, so this comparison isolates the value of deciding which pieces to fetch. Then give a second baseline the benefit of knowing in advance that it will always run at four bits. GPTQ can choose the four-bit weights directly and compensate for rounding errors during fitting.

| Four-bit execution | Perplexity ↓ | Milliseconds per token ↓ |
| --- | ---: | ---: |
| Uniform truncation | 5.84 | 36.39 |
| IncMoE | 5.68 | 37.62 |
| Fixed GPTQ | 5.60 | 36.18 |

On the NVIDIA H20, moving bits between tiles improved perplexity from 5.84 to 5.68 and added 1.23 milliseconds per token. That is evidence that the scheduler found something useful. Yet GPTQ reached 5.60 in 36.18 milliseconds per token and needed roughly half the raw weight payload in memory. Truncation has to accept whatever four-bit approximation falls out of the eight-bit representation. A dedicated four-bit fit can use its sixteen levels differently.

The task results complicate that judgment. IncMoE led the six-task mean **63.54 to 63.30**, with higher scores on GSM8K, TruthfulQA and MBPP. That average mixes different measures, including overlap with a reference answer on TruthfulQA and the fraction of programs passing tests on the first try on MBPP. The small lead does not establish a reliable advantage on every kind of request.

> “The paper does not yet show a serving setting where this flexibility **outweighs the extra memory and latency**.”
>
> [Reviewer 8zBk · Follow-up](https://openreview.net/forum?id=DIQey66k9W&noteId=NBbe6NH2TQ) · On serving costs

The authors’ storage comparison makes sense for a server that would otherwise keep several versions ready. On the same stored expert weights, increasing the execution budget from four to six bits brought perplexity down to 5.36, close to the full-precision 5.34. Decode time rose to 45.88 milliseconds per token. A fixed six-bit GPTQ model scored 5.42 in 44.71 milliseconds. Now the flexible system has a small quality advantage on this measure too.

How often would the service actually need to switch? A useful test would mix requests with different deadlines and quality targets, then give both systems the same total GPU memory. The fixed system could keep the versions that fit and use the remaining space for more requests. IncMoE could change precision as each token arrives. Count how many answers clear both the quality target and the deadline. That gives the ability to switch a measurable value.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=DIQey66k9W) · [Decoding test](https://openreview.net/forum?id=DIQey66k9W&noteId=RUkMaIaCl1) · [Stored bytes](https://openreview.net/forum?id=DIQey66k9W&noteId=ORlDTtopF8)

### [13. Quantization of reasoning models](post-training/13-reasoning.md#negative-results)

#### A four-bit winner needs five times as many reasoning tokens as its rival at three bits

On Qwen3-4B-Thinking-2507, [EMNLP 2026, Tables 1–2](https://aclanthology.org/2026.emnlp-main.2059.pdf#page=4) reports that AWQ beats GPTQ on a six-task reasoning mean at four bits, 73.2 to 71.6. At three bits AWQ trails 45.7 to 67.1, even though general-task scores are 60.3 and 61.0. On the same 100 MBPP problems, three-bit AWQ averages 49,609 reasoning tokens and scores 41%, against 9,704 tokens and 88% for GPTQ.

**Test.** Use the same prompts, stopping rule and generation budget for every format. Count completions and correct answers per million generated tokens. These greedy-decoding results on limited subsets warrant a full run before generalizing.

#### Is a second, more precise model worth keeping ready?

[RetryPrec: Precision as a Retry-Time Resource under an External Verifier](https://openreview.net/pdf?id=ICN47EWhiX)

Suppose a coding assistant can run its own unit tests. Most of the easy functions pass on the first try, so a fast four-bit model can take care of those. Now a function has failed twice. Would you spend the remaining time sampling the same model again, or give the original sixteen-bit weights one chance to get it right?

Even if every attempt starts from an empty conversation, the failures tell the service something. Imagine a collection of tasks where the four-bit model has a 90% chance of solving some and a 10% chance of solving others. After two independent tries, only one in a hundred of the easy tasks is still open, compared with 81 in a hundred of the hard ones. The model has learned nothing from its mistakes. The mix of problems waiting for another attempt has changed dramatically.

The crucial question is which problems the original model also finds hard. If both copies reliably fail on the same functions, the extra precision might buy very little. The authors measured the chance of success per second on the problems still open. For Qwen2.5-32B on code, four-bit GPTQ began ahead of BF16, 0.1176 against 0.0765. After two four-bit failures, both rates had fallen, but BF16 now led 0.0328 to 0.0295. On this group of problems the extra chance of success could justify a slower attempt.

RetryPrec uses a separate set of calibration problems to choose how many tries to give each copy. It runs the cheap attempts first and stops as soon as the verifier accepts a solution. The calculation assumes independent restarts and a verifier that accepts only correct answers. A coding agent that reads a stack trace and repairs its previous program would have a different chance of success on the next attempt.

The main comparison crossed three Qwen2.5 sizes, 7B, 32B and 72B, with four task families. For each setting the authors estimated success probabilities from 64 attempts per precision on each of 240 evaluation problems. They used those estimates to compare the schedules under the same deadline. On average, allowing a switch gained **2.83 percentage points** over spending the whole time on four-bit attempts.

> “once the memory needed to keep both copies loaded is counted as a cost, **the method chooses low precision throughout**”
>
> [Reviewer GURd · Official review](https://openreview.net/forum?id=ICN47EWhiX&noteId=e7B7WNeICT) · On charging for both models

**What does the server reserve while the first attempt runs?**

**Primary benchmark** · Serving efficiency · Maximize the fraction solved under the same time limit. Across twelve settings, switching reached 78.78%, versus 75.95% for repeating the low-precision model.

**Secondary checks** · Count both memory and time. The study also compares the policy with several other retry schedules on code, math, reasoning and agent tasks.

**Model and memory** · Qwen2.5-32B on code. The GPTQ four-bit checkpoint occupies 19.1 GB. Its BF16 counterpart occupies 67.4 GB. Keeping both ready takes 86.5 GB. The table gives each policy 1,617.6 GB-seconds.

In the 32B coding example, one four-bit attempt takes 4.37 seconds, a BF16 attempt takes 7.15 seconds and the switch adds 0.094 seconds. Five cheap attempts fit inside the original 24-second deadline. Switching is quick because both sets of weights are already in memory. Even a function that passes its first test has had the larger model standing by.

The paper asks what happens if the service pays for every gigabyte it reserves each second. Take the cost of keeping the 67.4 GB model available for 24 seconds, or 1,617.6 GB-seconds. A four-bit attempt now costs about 83.5 GB-seconds. The service can afford nineteen. With both models ready, two cheap attempts and one expensive attempt use about 1,382 GB-seconds. One more cheap attempt would put that schedule over budget.

| Attempts allowed | Resident memory | Problems solved ↑ |
| --- | ---: | ---: |
| 19 four-bit attempts | 19.1 GB | 86.78% |
| 2 four-bit, then 1 BF16 | 86.5 GB | 69.97% |

The nineteen-attempt schedule can take **83 seconds** if every attempt fails. A user who needs the answer in 24 seconds could never choose it. The two experiments describe different services. One promises a response by a deadline. The other lets a small job run longer in exchange for leaving room on the device for other work.

With both copies charged for the entire run, the original schedule search chose four-bit attempts alone in all twelve settings. The authors then considered loading the larger model only when needed or sending retries to a separate pool of servers. In their revised Table 37, switching regained a lead of 0.44 to 0.54 percentage points under the memory charge. The failures still identify a group worth sending to the better model. Whether that group is large enough to justify keeping a copy idle depends on who else can use it.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=ICN47EWhiX) · [Appendix B.7 and Table 22](https://openreview.net/pdf?id=ICN47EWhiX) · [Memory accounting](https://openreview.net/forum?id=ICN47EWhiX&noteId=uQDOKvVePA)

### [14. Evaluation, generalization and reliability](post-training/14-evaluation.md#negative-results)

#### A loss below one point can hide thirteen changed outcomes per hundred

On eight-shot GSM8K, [Accuracy is Not All You Need, NeurIPS 2024, Table 21](https://proceedings.neurips.cc/paper_files/paper/2024/file/e0e956681b04ac126679e8c7dd706b2e-Paper-Conference.pdf#page=20) reports that GPTQ W4A16 on Llama-3-70B loses 0.80 percentage points while correctness flips on 13.00% of questions. Let losses count correct answers that broke and gains count incorrect answers that became correct. Losses plus gains equal 13.00 and losses minus gains equal 0.80 per hundred. The implied rates are about 6.90 lost and 6.10 gained.

**Test.** Store paired outcomes. If the application depends on a subset of previously solved questions, measure its loss rate directly. The two aggregate equations cannot identify which questions were affected.

#### Better multilingual scores can accompany worse language compliance

For Command R+ 103B, [Findings of EMNLP 2024, Tables 1 and 6](https://aclanthology.org/2024.findings-emnlp.935.pdf#page=5) compares four-bit configurations. Switching from column-wise quantization to groupwise GPTQ raises non-English MGSM from 64.4 to 68.6 and multilingual MMLU from 63.8 to 65.7. Compliance with the requested language on every line drops from 92.8 to 90.5, against 91.5 in FP16.

**Measurement.** Score the requested language and correctness jointly on each prompt. A model that knows more answers can still return fewer usable replies. The published configurations change more than the grouping, so the table cannot isolate its causal effect.

## Book II · Quantization-Aware Training and Fine-Tuning

### [1. Learning scales, clipping and rounding](qat-finetuning/01-gradients.md#negative-results)

#### QUASAR · Was it the weighting or the search?

[QUASAR: Lowering the Loss Floor of Quantization-Aware Training with Loss-Aware Reconstruction](https://openreview.net/pdf?id=Dhg6TEC1WG)

A group of 128 weights contains just two outliers, −1.2 and 1.2. The others crowd much closer to zero. If we have two bits per weight, we get four numbers with which to represent the entire group. Do we spend two of those four numbers getting the outliers exactly right? The answer depends on how much a mistake on either outlier will hurt the model. QUASAR tries to infer that from information the optimizer already collects.

Here is a small calculation you can do by hand. Give 64 of the weights magnitude 0.12 and the other 62 ordinary weights magnitude 0.36, with equal numbers of positive and negative signs. Put the four levels at −1.2, −0.4, 0.4 and 1.2. The extremes land exactly on the grid. Every weight of magnitude 0.12 misses by 0.28 and every one of magnitude 0.36 misses by 0.04. The total squared error is 64 × 0.28² + 62 × 0.04², or about 5.12.

Now shrink the range to 30% of its original width, keeping the midpoint fixed. The levels become −0.36, −0.12, 0.12 and 0.36. All 126 ordinary weights are exact. Each outlier misses by 0.84, so the total cost is just 2 × 0.84², or about 1.41. The narrow grid wins easily. But give an error on either outlier four times the importance of an ordinary error and its cost rises to 5.64. The wide grid wins. Both ranges are candidates in the paper’s integer search. These invented weights let us see the tradeoff before the algorithm does its final fitting.

**Two decisions hidden inside a scale**

During quantization-aware training, a high-precision copy of the weights keeps changing. To run the model, the training code turns each group into low-bit integers and then reconstructs the numbers those integers stand for. One decision is which weights get the same integer. The second is what value each integer represents. On the wide grid, 0.12 and 0.36 both received the code for 0.4. Moving the level down to 0.36 helps both. Moving it any farther toward 0.12 makes the fit to 0.36 worse. There is no adjustment of the level that can give those two weights different values again. We have to change the assignment.

QUASAR tries 15 clipping ranges, from 30% to 100% in steps of five percentage points. For each assignment it fits the spacing and offset of the four reconstructed values. With the integers already chosen, this is a straight-line fit. The integer is the horizontal coordinate, the original weight is the vertical coordinate, and the line tells us what value to reconstruct. QUASAR scores the fits and uses the best candidate. It repeats the procedure as training moves the weights.

We can finish the fit for our 128 weights. Symmetry keeps the center at zero. Call the smaller positive level **a**. The other positive level must be 3a because the four levels are equally spaced. With the wide assignment, fitting the grid means minimizing 64(0.12 − a)² + 62(0.36 − a)² + 2(1.2 − 3a)². Setting the derivative to zero gives a = (64 × 0.12 + 62 × 0.36 + 6 × 1.2) ÷ (64 + 62 + 18), about 0.258. The outer level moves in to 0.775. The outliers still have their own codes, but even the wide assignment no longer represents them exactly.

For the narrow assignment, the 62 weights of magnitude 0.36 share a code with the outliers of the same sign. Replace a by 3a in the middle term. To give the two outliers four times the importance, multiply the last term by four before solving for a again. Here are the resulting costs after allowing each assignment its own best fit.

| Assignment in the worked example | Equal importance | Outlier errors count four times |
| --- | ---: | ---: |
| Wide range, preserve separate outlier codes | 2.23 | 3.01 |
| Narrow range, separate the small weights | 1.37 | 5.06 |

The winning assignment still changes. This time we know why. The line was free to move in both fits. What mattered was which pair of magnitudes had to share a code.

**What Adam remembers about each weight**

How could we tell in advance that the errors on those outliers should count four times as much? During training, each component of the gradient estimates the rate at which the loss changes as one weight moves. Adam keeps a moving average of the squares of those gradients. QUASAR gives a weight with a large running average more influence over the fitted line and the choice of candidate.

The distinction between a gradient and curvature matters here. Think of two possible loss curves for an error of size x, one equal to x² and the other to 100x². At zero, both have slope zero. The same small rounding error costs a hundred times as much on the second curve. Curvature describes that difference. Gradients measured on different batches can fluctuate even when their mean is near zero, so their squares can carry useful information. The running average still gives us no guarantee of recovering the curvature of either curve, and one number per weight cannot describe interactions between weights.

This is the sense in which the method borrows a second-order idea. Adam still decides how to update the high-precision weights. QUASAR uses a statistic Adam keeps to decide how to represent those weights in the low-precision forward pass. To judge that idea, the reviewer singled out the experiment in which the authors changed what the fit knew about individual weights.

> “The ablation study in Table 8 indicates that **most improvements originate from clipping-range search**.”
>
> [Reviewer x6Zb · Official review](https://openreview.net/forum?id=Dhg6TEC1WG&noteId=wzh9R5h7Kz) · On Table 8

**What would we keep if we could implement only part of QUASAR?**

The reviewer is asking about the value of that extra information. To answer, give the simpler method the same opportunity to change code assignments and refit the line at every step. Let every weight count equally. Comparing this version with the full method tells us what we gain by knowing which weights Adam considers important. Comparing the full method with ordinary training changes several things at once.

**Primary benchmark** · Output fidelity · Reduce training and evaluation loss. The student learns to imitate the original model. Held-out KL divergence measures how far their next-token probabilities differ on fresh text. Lower is better.

**Secondary checks** · Check whether the change helps MATH-500, SuperGPQA, LiveCodeBench v6, LongBench-v2 and RULER, which tests long-context retrieval.

**Model and memory** · Qwen3-4B-Thinking-2507. Two-bit linear weights in groups of 128 use about 0.25 GB of codes per billion compressed weights. Activations stay in BF16. Training still keeps higher-precision weights.

| Original Table 8 | Held-out KL ↓ |
| --- | ---: |
| Standard quantization-aware training | 0.175 |
| Adam weighting alone | 0.164 |
| Search only at initialization, equal weights | 0.172 |
| Search every step, equal weights | 0.114 |
| Search plus Adam weighting | 0.112 |

Start with the row that searches only at initialization. It reaches 0.172, very close to the ordinary run at 0.175. Repeat the uniform search throughout training and the loss falls to 0.114. This distinction matters if your first instinct is to spend more time calibrating the initial model. A good assignment for the first update can become a poor one as the high-precision weights move. The table gives us a reason to revisit the assignment, although it leaves open how often that needs to happen.

Using the rounded entries, the full method reduces held-out KL by 0.175 − 0.112 = 0.063. Repeated uniform search, including the refit, recovers 0.175 − 0.114 = 0.061. That is where **about 97%** comes from. The remaining 0.002 measures the advantage of adding Adam weighting to an already strong procedure in this run.

The order in which we add the changes matters. Start with the Adam fit instead and it saves 0.011, about 17% of the total improvement. Now search gets credit for the remaining 0.052. Both calculations use the same table. They disagree because some of the improvement each change achieves on its own disappears once the other is present. For someone who already runs the search, 0.002 is the relevant increment. For someone deciding whether to build a search at all, the 97% figure alone is a poor guide.

**The reviewer’s question led to a different result at four bits**

The authors repeated the comparison at three precisions during distillation on OpenPerfectBlend. These are new runs. Each number below is the percentage reduction in held-out KL relative to standard training at that precision. A larger reduction is better. For instance, the two-bit comparison below measures a fresh run of the full method. Its 35.3% reduction and the numbers in Table 8 need not agree exactly.

| Change to standard training | Two bits | Three bits | Four bits |
| --- | ---: | ---: | ---: |
| Adam weighting alone | 7.7% | 8.3% | 11.3% |
| Repeated uniform search | 34.7% | 20.2% | 8.1% |
| Both | 35.3% | 22.1% | 13.8% |

At four bits we have sixteen codes. Go back to the wide grid from the example. Its spacing drops from 0.8 to 0.16. The two positive weights 0.12 and 0.36, previously forced together, now round to 0.08 and 0.40. We can distinguish them without sacrificing the extremes. This offers a plausible explanation for why the advantage of searching falls so sharply. We would have to track which weights change codes in the actual model to test it.

There is a second reason to be careful about dismissing the weighting. In the authors’ two-bit task comparison, adding it to search raises the five-task average from 42.4 to 43.4. On RULER alone the gain is six points, from 56.7 to 62.7. Since RULER is one of the five tasks, its gain contributes 1.2 points to the average. The other four changes together contribute about −0.2. We cannot tell from the mean which of those four tasks gained or lost. We can tell that a reader interested in retrieving information from long documents has a reason to care about the supposedly marginal change.

**What would a better estimate of sensitivity buy?**

The authors also tried a more expensive sensitivity estimate at four bits. They used the original model to estimate how its predictions respond to pairs of weight changes within a layer. In this separate 4,096-step run, uniform fitting reached a held-out KL of 0.0167, Adam weighting reached 0.0157, and the richer curvature estimate reached 0.0146. Collecting that estimate took 1.9 GPU-hours and storing it took 52 GB. The extra accuracy of the estimate has a price that a running average already kept by Adam largely avoids.

One experiment I would still like to see is a shuffle. Take the same 128 importance scores and randomly reassign them within each group. Preserve the candidates, the update frequency and the training data. If the real scores beat the shuffled ones consistently, the association between a particular weight and its past gradients carries information. If the two behave alike, an uneven fit may be doing useful work even when it has little to do with identifying the sensitive weights. The existing comparison with equal weighting leaves those possibilities entangled.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=Dhg6TEC1WG) · [Original Table 8](https://openreview.net/pdf?id=Dhg6TEC1WG) · [Additional runs](https://openreview.net/forum?id=Dhg6TEC1WG&noteId=mTJUennwwf) · [Curvature comparison](https://openreview.net/forum?id=Dhg6TEC1WG&noteId=gpusSKtYZl)

#### A larger model trained for more tokens can learn less

Treat rounding as the identity during backpropagation and expect scale to compensate for coarse arithmetic. In [QuEST, ICML 2025, Tables 1 and 4](https://proceedings.mlr.press/v267/panferov25a.html), moving from 30M to 50M non-embedding parameters and 3B to 5B training tokens worsens C4 validation loss for the plain straight-through baseline at all four tested precisions. W4A4 goes from 3.792 to 4.040. W1A1 goes from 5.256 to 6.867. With learned step sizes W1A1 instead improves from 3.991 to 3.862.

**Control.** Compare the slope under multiple scale estimators before extrapolating a training curve. This is a two-size reversal with a specific baseline. Several stronger methods also use straight-through gradients.

### [2. From block reconstruction to end-to-end QAT](qat-finetuning/02-reconstruction.md#negative-results)

#### Stopping weights from changing bins can suppress useful learning

Repeated flips across rounding boundaries look wasteful. In [Overcoming Oscillations, ICML 2022, Table 4](https://proceedings.mlr.press/v162/nagel22a/nagel22a.pdf#page=7), a fixed penalty reduces oscillating weights in three-bit MobileNetV2 from 4.93% to 0.01%. ImageNet accuracy appears to rise from 64.97% to 68.04%. After both networks refresh batch-normalization statistics, the comparison reverses to 69.50% versus 68.57%. Ramping up the penalty leaves 1.11% oscillating yet reaches 70.26%.

**Test.** Recompute statistics for every arm and compare early and late changes separately. The experiment used three seeds and eight-bit boundary layers. The batch-normalization mechanism is specific to this architecture.

#### Keeping the last block precise backfired at a billion parameters

[Where the FP4 Pretraining Gap Sits, and Why That Decides What Transfers Across Scale](https://openreview.net/pdf?id=eEicXkAWDk)

An error in the first transformer block travels through many layers that could learn to correct it. An error in the last block reaches the output almost immediately. If there is enough compute to keep one block in higher precision throughout training, the last block looks like a sensible place to spend it.

The catch is that the model is still learning. The last block reads whatever the preceding block has learned to produce, and the gradient it sends back helps decide what that preceding block will produce next time. Protecting one side of this exchange changes the learning problem on both sides.

**Primary benchmark** · Training loss · Close the training-loss gap to an otherwise comparable BF16 run on FineWeb-Edu. A smaller gap, measured in nats, is better.

**Secondary checks** · Track gradient clipping and whether the improvement transfers to larger models. The reviewer asks for validation loss on unseen data. No 1B validation result appears in the archived exchange.

**Model and memory** · Llama-style models of 60M, 130M and 1B parameters. NVFP4 rounding is simulated with BF16 matrix multiplication. These experiments test training behavior and provide no measured memory saving.

The authors compared two ways to ration higher precision. One keeps the last block in BF16 from the first update. The other gives every block BF16 only at the end. The first strategy gives the output a consistently precise path through the final block. The second lets all the blocks adjust together after low-precision training. These schedules spend different amounts of higher-precision compute, so the comparison tells us about behavior under training rather than which run would finish sooner.

The smaller models gave a good reason to try the first strategy at scale. Keeping the last block in BF16 closed **33% of the gap at 60 million parameters and 31% at 130 million**. The authors then trained a billion-parameter model on 20 billion tokens. It had 22 blocks, so protecting one left 21 running with simulated NVFP4 rounding.

| Precision schedule at 1B | Final training-loss gap ↓ |
| --- | ---: |
| NVFP4 throughout | 0.0863 |
| Last block always BF16, run 1 | 0.182 |
| Last block always BF16, run 2 | 0.180 |
| All blocks BF16 for the final 3% | 0.0655 |

**What the training logs show near the precision boundary**

Both attempts to protect the final block **more than doubled the gap**. The training logs narrow down when to look for trouble. Around steps 12,000 to 14,000, near the peak learning rate, unusually large gradients appeared in the projection that writes the penultimate block’s output and in several attention projections in the final block. The global gradient norm reached the clipping threshold for several thousand steps.

Clipping limits how far a large gradient can push the weights. When the limit applies to the whole model, a surge in a few matrices can also shrink the updates received by many quiet ones. That gives a plausible way for a disturbance at one boundary to affect training elsewhere. The logs cannot tell us what started the surge or how much of the final loss it explains.

Timing made a difference. Switching the entire model to BF16 for the final 3% of an otherwise low-precision run reduced the gap to 0.0655. Adding the same finish to the two runs that had protected the final block from the start left gaps of 0.139 and 0.131. Even after the rounding stopped, the models retained a substantial difference from their earlier training.

> “Can you report **held-out validation loss at 1B**?”
>
> [Reviewer oi96 · Official review](https://openreview.net/forum?id=eEicXkAWDk&noteId=AQlBA4BJc5) · Related question about validation

The reviewer asks about a different consequence of the instability. Training loss measures how well the model predicts the stream it is learning from. Predictions on unseen text would tell us whether the damage extends beyond that stream. The paper has one fully NVFP4 run at 1B and averages the final 500 steps for the unstable runs versus 1,000 for the others.

A useful replay would start from one checkpoint just before the gradient surge, use the same batches in each branch and change only the final block’s precision. Record how often clipping occurs and evaluate the branches on the same unseen text. If the surge follows the precision switch but validation loss stays level, that would change how much weight to give the striking training curves.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=eEicXkAWDk) · [Appendix F and Table 8](https://openreview.net/pdf?id=eEicXkAWDk)

### [3. Training with quantized activations, attention and KV states](qat-finetuning/03-attention.md#negative-results)

#### The model could predict prose again. Could it still find a code?

[Quality Recovery for Quantized KV Caches via Low-Rank Attention Adaptation](https://openreview.net/pdf?id=FYmK6zNgGt)

Imagine a page of records that pairs each vault with an eight-digit code. You want the code for one particular vault. A model that has learned the format of the page can be very good at predicting the words “the code for vault” and very good at predicting that eight digits come next. The only part of the answer you care about is which eight digits. The other records on the page give it plenty of plausible ways to be wrong.

Each time the model reads a token it saves a key and a value. A later token supplies a query. How well the query matches each stored key determines how much of the corresponding value goes into the result. In the vault example, a useful attention head might give a large weight to the right record and very small weights to the decoys. The model has to preserve both the ability to find the record and enough of its contents to produce the answer.

KVLoRA starts from an appealing engineering constraint. Suppose a serving system already knows how to pack these keys and values into two bits per component. Changing the format could mean changing the code that writes the cache, reads it and computes attention. Could we teach the model to live with that format instead? A small trainable change to the projections that produce queries, keys and values lets the model adjust what it writes and how it looks things up. The rest of the weights stay fixed.

During training the student actually packs and reconstructs the cache. The same model with a floating-point cache supplies the predictions it should imitate. This gives the student a learning signal at many positions in ordinary text, without anyone having to write a collection of memory questions. If the student learns to compensate for the rounding errors there, we might hope the same adjustment will let it look up a vault code.

> “**near-floating perplexity does not restore long-context retrieval**, which argues against perplexity-only evaluation of KV-cache quantizers.”
>
> [Reviewer MwXB · Official review](https://openreview.net/forum?id=FYmK6zNgGt&noteId=Kr9qUeiKt4) · On the two-bit cache

**What does 99.8% recovery mean?**

**Primary benchmark** · Perplexity · Restore next-token prediction on held-out text while keeping the packed cache format fixed. Lower perplexity means better prediction.

**Secondary checks** · Exact retrieval of an eight-digit code among decoys. Each row compares the same 180 problems. The paper also evaluates other models and cache formats.

**Model and memory** · TinyLlama-1.1B. The weights stay in FP16. Only the cache uses two-bit keys and values in groups of 64. The rank-48 adapters trained on 20 million tokens of WikiText-103.

The authors varied the rank of the adapters, which controls how much freedom the projections have to change. They selected checkpoints by perplexity on validation text, then trained two more copies at the chosen rank. For the three-run check they used a fresh set of 180 retrieval problems. The target record could occur near the beginning, middle or end of a prompt of 512 to 1,536 tokens. The first eight-digit code the model produced had to match exactly. The calibration text contained no examples of this task.

| Cache used for prediction | Perplexity ↓ | Codes found out of 180 ↑ |
| --- | ---: | ---: |
| Floating point | 10.40 | 170 |
| Two bits, no adapter | 576.10 | 0 |
| Two bits, trained adapter | 11.40 | 11, 12 and 11 across three runs |

Read down the perplexity column first. Lower is better. The two-bit cache starts 565.70 points above the floating reference. Training removes 564.70 of those points. Dividing one number by the other gives the remarkable 99.8%. A system that started at 12.40 and ended at exactly the same 11.40 against the same reference would get credit for only 50% recovery. The difference between 99.8% and 50% in that example tells you how badly the system broke before anyone tried to fix it.

Now count correct answers. The best of the three runs regained **12 of the 170 lost answers**, about 7%. It is a real improvement over zero. As a way of finding the right record it remains almost unusable. Perplexity averages the surprise of the next token over a text corpus. The retrieval score gives an entire example zero credit for a single wrong digit. The two tests also use different material. A model can get steadily better on common patterns in prose while learning very little about choosing one arbitrary code in the presence of decoys.

**Did the adapter run out of capacity, or was the right record hard to locate?**

The first explanation suggests a straightforward escalation. Double the rank to 96 and let the model see 40 million tokens. The authors did that after review and obtained 9 correct answers out of 180. The run used a separate schedule and a different set of prompts, so the drop from 12 to 9 tells us little. What matters is that the much larger attempt also finished a long way from 170.

The more revealing experiment took the adapter out entirely. The authors compressed only one side of the cache at a time. This left the model with one intact part of the lookup process and one damaged part.

| Key precision | Value precision | Correct codes out of 180 |
| --- | ---: | ---: |
| Two bits | 16 bits | 0 |
| 16 bits | Two bits | 158 |

If the main difficulty were that a two-bit value had thrown away the contents of the answer, keeping the values at 16 bits should have helped. It did very little good to have a precise record available when the model could not reliably select it. Conversely, with precise keys the model could recover many answers even through heavily compressed values. This is good evidence about where to investigate the failure in TinyLlama. We would still need to examine attention scores to learn whether the correct position had dropped below a decoy or whether its information had been diluted across many positions.

There is an important positive result in the same paper. In a separate four-bit comparison, the floating cache got 171 correct and the packed cache already got 163. Three adapted models got 168, 169 and 167. Here the model could usually locate the right record before training began, and the adapter recovered several of the remaining mistakes.

**What an exact-match score leaves out**

There is a way to make this diagnosis sharper using the SIEVE study in the chapter on attention caches. Its authors counted how often an answer began with the right digits and how often it belonged to a different record. A zero on TinyLlama’s exact-match test conceals that distinction. Even the two-bit key run that got zero correct might have found the beginning of many codes. Before concluding that the model always looked in the wrong place, I would want to see those partial answers.

If I had to decide whether to keep training the two-bit system, I would first measure how often the correct record outranks its closest decoy. I would then compare an adapter trained to increase that margin with a cache that spends more bits on keys and fewer elsewhere. Both would have to fit the same measured byte budget. The 16-bit key experiment diagnoses where precision helps. It has yet to show how much of that benefit we can afford.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=FYmK6zNgGt) · [Tables 3–4](https://openreview.net/pdf?id=FYmK6zNgGt) · [Larger run and key test](https://openreview.net/forum?id=FYmK6zNgGt&noteId=SB6CPRMKam)

### [4. Training binary, ternary and vector-quantized models](qat-finetuning/04-discrete.md#negative-results)

#### A head start almost disappeared after training

[RoleQ: Role-Aligned Scales for Converting Language Models to Ternary](https://openreview.net/pdf?id=QsD8PLNCMA)

A better way to group ternary weights could buy accuracy without spending another bit on each weight. That promise looks especially attractive if the grouping rule works just by inspecting the architecture. RoleQ offers such a rule. The question is how much of its advantage survives once both models get a chance to learn from their mistakes.

Each ternary code says whether a weight is positive, negative or zero. A shared number called a scale supplies the size of every nonzero weight in its group. The choice of who shares that number can decide whether a small but useful signal survives.

Imagine two neurons writing into the same two coordinates of a transformer’s running representation. The first adds 0.1 to one coordinate and subtracts 0.1 from the other. The second adds 2 to both. Give each output coordinate one scale and it has to serve both 0.1 and 2. A scale near 2 rounds the first neuron’s contribution away. Give each neuron its own scale and this particular pair of signals can be represented exactly, with the same two scales.

RoleQ applies that reasoning to the two jobs a neuron does. When the neuron reads from the running representation, its incoming weights occupy a row of the matrix. When it writes back, its outgoing weights occupy a column. The usual per-output-channel rule (per-OC) already keeps the incoming weights together. The interesting change is to group the outgoing weights by column too. The example shows why this can help. Whether actual trained weights have the right pattern is an empirical question.

**Primary benchmark** · Perplexity · Reduce WikiText-2 perplexity at the same stored weight budget. Compare the placements both before and after scale distillation.

**Secondary checks** · Check knowledge on five-shot MMLU and average zero-shot accuracy on PIQA, ARC-Easy, ARC-Challenge, HellaSwag, WinoGrande, BoolQ and OpenBookQA.

**Model and memory** · Qwen3-8B-Base with one ternary plane. Both methods use about 1.59 bits per weight, roughly 1.59 GB at 8B before other storage costs. Both get the same rotation recipe and training budget.

**What can still change after the zeros are fixed?**

The reviewer asked for both placements to go through the full conversion procedure. That matters because the authors also rotate the coordinates before rounding and then train the compressed model to imitate the original. To isolate the value of placement, the ordinary grouping needs both opportunities.

The training step, called scale distillation or SD, leaves every ternary code fixed. Only the scales and the gains in the normalization layers can move. Together these amount to about 0.024% of the parameters in the 8B model’s transformer body. The authors ran 400 updates on 3,200 passages of 512 tokens each, using the original model’s next-token probabilities as targets. This stage took about two hours on one A100.

| Scale placement | Perplexity before ↓ | After SD ↓ | MMLU after SD ↑ |
| --- | ---: | ---: | ---: |
| Per output channel | 28.53 | 11.48 | 48.91% |
| RoleQ | 22.42 | 11.33 | 47.59% |

The initial 6.11-point perplexity advantage shrank to **0.15 points**. A scale fitted to one weight vector has a narrow job. During distillation the scale can change in response to the mistakes of the complete model, including errors made by other layers. A group can therefore become more useful even though none of its zeros can turn back into nonzero weights.

> “Under the full pipeline at 8B, **RoleQ and per-OC tie after SD** (per-OC is even ahead on MMLU)”
>
> [Reviewer B8BY · Follow-up](https://openreview.net/forum?id=QsD8PLNCMA&noteId=W8gfRzEdLM) · On the comparison after distillation

The reviewer’s tie is a judgment about the size of the remaining differences. After training, the seven-task average slightly favored RoleQ, 60.33% to 59.94%. MMLU went the other way. Across just two RoleQ seeds, MMLU ranged from 44.9% to 50.3%, enough to put the 48.91% from the ordinary grouping comfortably inside that range.

The distinction is easiest to see alongside QUASAR. In that experiment the training code can change which weights share a code at every step. Here a weight that started at zero stays at zero. A great deal of the damage from an awkward grouping can nevertheless be repaired by adjusting the sizes of the surviving weights. We would miss that if we stopped the comparison as soon as the weights were first rounded.

There are still two reasons to care about placement. The authors report that at 14B the advantage survived distillation on all three measures. And at 8B the results leave a practical question unanswered. If the goal is to reach a specified quality quickly, how many updates does each grouping need? Saving intermediate checkpoints would tell us whether that large initial lead buys any time on the GPU.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=QsD8PLNCMA) · [Matched comparisons](https://openreview.net/forum?id=QsD8PLNCMA&noteId=rRZfWKdecV) · [Scale and seed comparisons](https://openreview.net/forum?id=QsD8PLNCMA&noteId=qwknxCD5X1)

### [5. Distillation, generated data and reasoning](qat-finetuning/05-distillation.md#negative-results)

#### A cheaper teacher gave the student less to learn

[Quantization Can Preserve Verification While Degrading Self-Generated Supervision](https://openreview.net/pdf?id=J09wbKGDLf)

Generating worked solutions can be one of the most expensive parts of teaching a model mathematics. A four-bit copy of the teacher takes much less space. If it can still tell a good answer from a bad one, it is tempting to let that copy write the solutions too, discard unfinished attempts and train on the rest.

The first part of the plan looked promising. On the hardest level of MATH-500 the authors gave several versions of Gemma and Qwen the same sets of candidate answers to score. They measured how often a correct answer outranked an incorrect one. Across nine planned comparisons of three- and four-bit judges with their full-precision counterparts, the differences stayed within the authors’ chosen tolerance of 0.025 on a scale from zero to one.

Writing training examples asks something extra of the model. Two solutions can both end in 42. One may introduce a useful equation, solve it and stop. The other may spend hundreds of tokens trying things, backing up and repeating a calculation. An answer checker can accept both. A learner trained to predict every token receives a very different lesson from each.

**Primary benchmark** · Reasoning · Measure how much the learner’s math accuracy changes after training on completed solutions. The main test deliberately selects problems the model can solve some of the time.

**Secondary checks** · Check the result on MATH-500. Also measure how well the model ranks candidate answers, whether solutions are correct and whether the learner finishes its own answers.

**Model and memory** · Gemma 4 12B. The nominal weight payload is 24 GB for BF16 and 6 GB for four-bit NF4 before overhead. The student trained on 477 BF16 solutions or 483 NF4 solutions. Changes below are percentage points.

**Who wrote the examples, and who learned from them?**

To separate the writer’s contribution from the learner’s, the authors took Gemma 4 12B-it and varied the precision on each side independently. For each source of solutions, both learners saw exactly the same examples. Each run started from its own base checkpoint and trained a rank-16 adapter for two passes over the worked solutions. The loss covered the solution tokens and excluded the question.

The BF16 set covered 272 problems and the NF4 set 275. Matching the counts this closely ruled out one simple explanation for a large gap, that one teacher had supplied far more practice. The sets still differed in final-answer correctness, 88.6% for BF16 versus 83.0% for NF4.

The main test used 300 separate problems. Before training, the BF16 model had solved each of them on one to three of four attempts. These are precisely the questions where a shift from unreliable to consistent success has room to show up. Each cell below measures a change from that learner’s own starting accuracy.

| Student | BF16 solutions | NF4 solutions |
| --- | ---: | ---: |
| Four-bit NF4 | +21.4 | +2.5 |
| BF16 | +0.6 | −21.7 |

Read across the first row. Keeping the four-bit learner fixed, changing the source of its lessons bought **18.9 accuracy points** on the selected problems. The BF16 source led in all five paired runs. On MATH-500 the advantage was 4.6 points. The choice of problems makes a substantial difference to the size of the effect.

The second row is more troubling. Even a learner that retained its BF16 weights lost 21.7 points after training on the four-bit model’s solutions. The learner’s own weight precision cannot by itself account for that loss.

> “The 12B penalty **appears largely through increased truncation**, and all learning experiments use one adapter-SFT recipe.”
>
> [Reviewer nrpp · Official review](https://openreview.net/forum?id=J09wbKGDLf&noteId=w60crlJU6r) · On unfinished answers

**Where did the end of the solution go?**

There are three places a solution can end prematurely. The teacher can hit its generation limit. A finished example can lose its ending when the question and solution are packed into a training sequence capped at 2,048 tokens. And the trained student can run out of room during the test. The authors screened for completion at the first stage. They acknowledge that some retained examples could still be clipped at the second.

The third stage left a measurable trace. After training on NF4 solutions, the BF16 learner’s rate of running out of room rose by **24.7 percentage points**. That makes stopping behavior a serious candidate for further investigation. It leaves open which properties of the training text taught the learner to continue for so long.

A practical test would preserve every ending in the training data and evaluate each learner twice, once at the original generation limit and once with more room. Count how many extra answers finish and how many of those answers are correct. A student that needs more time to reach the right answer poses a different problem for deployment from one that finishes on time with the wrong arithmetic.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=J09wbKGDLf) · [Figure 1 and matched coverage](https://openreview.net/pdf?id=J09wbKGDLf)

### [6. Fine-tuning a frozen quantized model](qat-finetuning/06-frozen.md#negative-results)

#### An adapter that restores general knowledge can fail at specialization

Restrict updates to a grid so they merge without extra rounding. In [LoTA-QAF, NeurIPS 2025, Table 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/9a16935bf54c4af233e25d998b7f4a2c-Paper-Conference.pdf#page=7), the method beats GPTQ with 16-bit LoRA on all twelve five-shot MMLU comparisons after Alpaca tuning. With separate task-specific tuning it wins just two of 36 comparisons across GSM8K, SQL and ViGGO. At two bits on Qwen2.5-14B, the MMLU advantage is 47.80 versus 42.66, while SQL falls to 62.80 versus 80.60.

**Decision.** Compare both methods against the intended deployment. A separate floating adapter affords additional capacity and costs extra bytes. Test recovery of old skills separately from acquisition of new ones.

### [7. Adapter initialization and rank allocation](qat-finetuning/07-initialization.md#negative-results)

#### Can calibration perplexity choose a good adapter rank?

A natural shortcut ranks bit widths and adapter ranks by calibration perplexity, then fine-tunes the winner. [AutoQRA, ICML 2026, Figure 1 and Table 6](https://proceedings.mlr.press/v306/zhou26bm.html) reports a correlation of only 0.46 between its static measure and post-training accuracy, with frequent changes of order. Finer optimization also has a price. On Qwen2.5-3B, going from layer-level to tensor-level allocation raises the mean from 66.33 to 66.72 and search time from 55 minutes to 3.6 hours. Average bits and rank also change.

**Test.** Keep several candidates with similar initial perplexity but different rank placements. Measure how often short training recovers the final winner before trusting either selection rule.

### [8. Merging updates into low-bit weights](qat-finetuning/08-merging.md#negative-results)

#### Merging more often can erase late updates

Repeatedly fold a low-rank update into an NF4 base to reuse the adapter capacity. In [LoQT, NeurIPS 2024, Figure 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/d0c6bc641a56bebee9d985b937307367-Paper-Conference.pdf#page=8), the 130M C4 run stagnates early with ordinary repeated quantization. Carrying merge error forward improves perplexity by about 3.5 points. Increasing the interval between merges adds about another 1.5. As learning rates decay, a fixed interval can accumulate too little change to cross rounding boundaries.

**Test.** Plot the fraction of intended update energy retained by each merge. Match the total number of merges when comparing schedules, so that timing and cumulative rounding count can be separated.

### [9. Updating quantized parameters directly](qat-finetuning/09-direct.md#negative-results)

#### Unbiased rounding keeps a run alive while scaling gets worse

Remove the high-precision master weights and round each FP8 update stochastically. In [ECO, ICML 2026, Tables 1–2](https://proceedings.mlr.press/v306/nikdan26a.html), nearest rounding diverges at all six tested sizes. Stochastic rounding finishes, yet C4 validation loss rises from 2.8378 at 430M to 2.9471 at 800M with more training tokens. Feeding rounding error into momentum alongside stochastic rounding restores the downward trend, 2.6544 to 2.5399. In a separate INT4 DeepSeek-MoE fine-tune, both ordinary rounding schemes diverge without masters.

**Control.** Match random seeds and trace accumulated update error over time. A single unbiased rounding operation does not guarantee a useful training trajectory.

#### Giving the second moment finer scales can destabilize Adam

On GPT-2 Medium for E2E-NLG, [Memory Efficient Optimizers with 4-bit States, NeurIPS 2023, Table 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/3122aaa22b2fe83f9cead1a696f65ceb-Paper-Conference.pdf#page=6) holds the first-moment quantizer fixed and changes how the second is encoded. With a dynamic-exponent grid that admits zero and no stable embedding, shrinking blocks from 2,048 to 128 raises the unstable fraction from one of three runs to two of three. At 128, stochastic rounding leaves one failure. Removing zero yields three stable runs and 67.4 BLEU, against 67.7 for 32-bit AdamW.

**Diagnostic.** Inspect the smallest denominators in the update, since tiny second moments can amplify noise. Three runs motivate this check but give a weak estimate of failure probability.

#### Sending smaller groups cannot compensate for sending the wrong quantity

In sharded training, why transmit full-precision parameters if four bits suffice for inference? [SDP4Bit, NeurIPS 2024, Tables 1 and 3](https://proceedings.neurips.cc/paper_files/paper/2024/file/10826a1a80f816ea98d559d7c7a97973-Paper-Conference.pdf#page=8) reports final Pile validation loss of 2.29392 without compression for GPT-125M. Sending four-bit weights in groups of 2,048 raises it to 2.57312. Groups of 32 recover only part of the gap at 2.39580. Sending quantized weight differences at group size 2,048 reaches 2.29274. The ordering also holds at 1.3B.

**Test.** Account for the reference copy needed to reconstruct each update. This comparison concerns communication during training. It gives no estimate of the quality of a standalone four-bit checkpoint.
