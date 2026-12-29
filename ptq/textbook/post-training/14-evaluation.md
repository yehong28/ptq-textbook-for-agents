# Evaluation, generalization and reliability

## Core

- [Evaluating Quantized Large Language Models (2024)](https://arxiv.org/abs/2402.18158) — Separate comparisons of weights, activations and KV caches across model families establish the need to specify exactly what was quantized. A whole-model score can still hide interactions among those components.

- [A Comprehensive Evaluation of Quantization Strategies for Large Language Models (2024)](https://arxiv.org/abs/2402.16775) — Jin and colleagues compare capability and alignment metrics and study how well perplexity tracks them. Their framework gives a starting point for testing when a cheap proxy can select among viable builds of the same model.

- [Accuracy Is Not All You Need (2024)](https://arxiv.org/abs/2407.09141) — Matching individual predictions reveals newly solved and newly lost items behind similar aggregate scores. These paired outcomes are the basic data needed to distinguish quality change from behavior change.

- [How Does Quantization Affect Multilingual LLMs? (2024)](https://arxiv.org/abs/2407.03211) — Human judgments, automated benchmarks and model-based evaluation reveal different estimates of quality loss. This makes the evaluation instrument itself a candidate explanation for an apparent gain or regression.

## Methods

### Generalization across prompts, models and tasks

- [Evaluating the Generalization Ability of Quantized LLMs (2024)](https://arxiv.org/abs/2406.12928) — A cross-distribution benchmark tests whether matching calibration and evaluation data suffices. Results on particular language-model pairs leave transfer to new prompts and architectures open.

- [Exploring the Trade-Offs (2024)](https://arxiv.org/abs/2409.11055) — Instruction-tuned comparisons span method, model size and difficulty, including instruction following and hallucination detection. Comparing a smaller native model with a larger compressed one answers a different question from measuring the effect of quantization alone.

- [The Uneven Impact of Post-Training Quantization in Machine Translation (2025)](https://arxiv.org/abs/2508.20893) — Translation experiments vary method, model size, decoding and calibration language. A language-specific drop can arise from their interaction even when the pooled score barely moves.

- [Task-Stratified Knowledge Scaling Laws for Post-Training Quantized Large Language Models (2025)](https://arxiv.org/abs/2508.18609) — Separate scaling relationships for memorization, application and reasoning incorporate bit width, group size and calibration size. Extrapolation to an unseen model family is a stronger test than fitting additional configurations of known families.

- [What Single-Prompt Accuracy Misses (2026)](https://arxiv.org/abs/2605.02038) — Multiple prompt variants expose variation in accuracy, confidence and parseability. This general evaluation design supplies a baseline for testing whether quantization amplifies existing sensitivity to phrasing.

- [When Calibration Data Matter in Sub-4-Bit Language Model Quantization (2026)](https://arxiv.org/abs/2611.11079) — FragCal-DC identifies fragile task families and supplements generic calibration text. Its method-dependent effects motivate a final test on tasks excluded from the initial fragility scan.

### Attribution from decisions to distributions

- [When Quantization Affects Confidence of Large Language Models? (2024)](https://arxiv.org/abs/2405.00632) — Tracking confidence in the true label reveals changes even when the winning answer stays fixed. A lower confidence level alone cannot establish worse calibration.

- [The Illusion of Equivalency (2026)](https://arxiv.org/abs/2607.08734) — Correctness Agreement measures overlap between successes of original and quantized models. Interpretation depends on the marginal pass rates and on whether a task has several valid answers.

- [Which Decisions Low-Bit Quantization Breaks, and How to Predict Them (2026)](https://arxiv.org/abs/2608.06564) — Modeling changes to paired first-token margins separates systematic shrinkage, offset and residual dispersion. A single-token model leaves decisions expressed through several tokens unresolved.

- [Accuracy Is Not Enough (2026)](https://arxiv.org/abs/2609.07664) — Jensen-Shannon and total variation distances compare full-vocabulary distributions at the decision boundary. High fidelity matters for imitation, while an independently scored answer determines task correctness.

- [Broken on Arrival (2026)](https://arxiv.org/abs/2609.05881) — A short functional screen, full code tests and controlled rebuilds isolate failures of actual released artifacts. Restoring the right template or correcting a scorer can change the verdict without changing weights.

### Reliability, truthfulness and group effects

- [Investigating the Impact of Quantization Methods on the Safety and Reliability of Large Language Models (2025)](https://arxiv.org/abs/2502.15799) — OpenMiniSafety compares behavior after different compression and adaptation procedures. Differences among training recipes complicate attribution to bit width alone.

- [Quantized but Deceptive? (2025)](https://arxiv.org/abs/2508.19432) — TruthfulnessEval separates logical reasoning, common sense and imitative falsehoods. The distinction helps test whether an observed change reflects factual knowledge, reasoning or response policy.

- [Investigating Social Bias Changes in Quantized Language Models (2026)](https://arxiv.org/abs/2602.06181) — Paired bias transitions expose changes in both directions that cancel in an average. Their association with uncertainty does not establish whether uncertainty causes the changes.

- [Reliability Scaling Laws for Quantized Large Language Models (2026)](https://arxiv.org/abs/2607.10855) — Uncertainty, probability calibration and robustness are evaluated across model sizes and precisions. A scaling fit can conceal abrupt failure in a small subgroup.

- [Target-Aware Calibration Data Selection for Preserving Uncertainty in Quantized Language Models (2026)](https://arxiv.org/abs/2608.21019) — DPQ builds mixtures around examples where the reference is doubtful. Preserving the original uncertainty and improving calibration against ground truth remain distinct goals.

- [Measurement Artifacts in Trustworthiness Evaluations of Quantized Small Language Models (2026)](https://arxiv.org/abs/2611.32848) — Matched items and human annotations separate behavior change from the instrument's response to compression. Scorer interactions measured on small models require validation on larger ones.

- [The Compression Tax (2026)](https://arxiv.org/abs/2612.24159) — A paired audit uses prompt-level comparisons and multiplicity correction to examine redistribution of failures. Small subgroup contrasts remain uncertain even when their raw point estimates look large.

### Statistical designs for comparing two checkpoints

- [Adding Error Bars to Evals (2024)](https://arxiv.org/abs/2411.00640) — An explicit population of questions supports uncertainty estimates for model differences and evaluation planning. A paired interval for one checkpoint does not cover variation across quantizer fits.

- [Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints (2025)](https://arxiv.org/abs/2503.01747) — Small specialized suites can give misleading normal approximations. A comparison with few discordant items can face the same difficulty even on a larger benchmark.

- [Higher-Order Confidence Intervals for Large Language Model Evaluation (2026)](https://arxiv.org/abs/2612.40927) — Additional runs on a subset of problems help estimate fluctuations of mean differences across stochastic evaluations. Conditions on within-problem variation matter when many answers are deterministic.

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#p14)

[INT4 language model failures](../../../output/main-conference.html#paper-Q058) · [Accuracy Is Not All You Need](../../../output/main-conference.html#paper-Q392) · [Evaluating Quantized LLMs](../../../output/main-conference.html#paper-Q075) · [Ex Uno Pluria](../../../output/main-conference.html#paper-Q394) · [Exploiting LLM Quantization](../../../output/main-conference.html#paper-Q365) · [Mind the Gap](../../../output/main-conference.html#paper-Q102) · [Q-Resafe](../../../output/main-conference.html#paper-Q097) · [Softmax saturation](../../../output/main-conference.html#paper-Q179)

### Manuscript studies

#### I.14.1 · Understanding Int4 Quantization for Language Models: Latency Speedup, Composability, and Failure Cases

**ICML 2023 · #058** · Xiaoxia Wu, Cheng Li, Reza Yazdani Aminabadi, Zhewei Yao, Yuxiong He

[Paper](https://proceedings.mlr.press/v202/wu23k/wu23k.pdf) · [Proceedings](https://proceedings.mlr.press/v202/wu23k.html) · [OpenReview](https://openreview.net/forum?id=q1WGm3hItW)

##### What the paper does  ·  [pp. 1–3](https://proceedings.mlr.press/v202/wu23k/wu23k.pdf#page=1) · [pp. 6–7](https://proceedings.mlr.press/v202/wu23k/wu23k.pdf#page=6)

The training procedure starts with a full-precision language model and simulates four-bit weights and activations while adapting it. Knowledge distillation supplies targets from the full-precision teacher. The study varies how that teacher was trained and examines the range of values the student must represent at each position.

The authors apply quantization to the linear layers. For a symmetric grid the forward computation divides by a scale, clips to the signed integer range, rounds and multiplies by the scale again. The asymmetric version also adjusts the offset. The training search varies grouping, clipping values, learning rate, dropout, duration and the terms used to match the teacher.

##### How the authors studied it  ·  [pp. 1–3](https://proceedings.mlr.press/v202/wu23k/wu23k.pdf#page=1) · [pp. 6–7](https://proceedings.mlr.press/v202/wu23k/wu23k.pdf#page=6)

The authors compare a pretrained GPT-2 Base checkpoint with a model trained from scratch on WikiText-103. Both go through four-bit quantization-aware training with distillation. They plot activation ranges by token position at layers 1, 5, 9 and 12. A separate experiment trains GPT-2 Base and Medium with normalization placed before or after the residual operation.

Figure 5 measures the range at the second linear map in the feed-forward block. For each token position the authors subtract the minimum from the maximum across 3,072 hidden coordinates and plot the average with a standard deviation band. For the normalization comparison they compute a separate increase in perplexity from each model’s own FP32 checkpoint to its distilled W4A4 version.

##### Reported results  ·  [pp. 1–2](https://proceedings.mlr.press/v202/wu23k/wu23k.pdf#page=1) · [pp. 6–7](https://proceedings.mlr.press/v202/wu23k/wu23k.pdf#page=6)

On WikiText-103, FP32 GPT-2 Base scored 17.46 perplexity when initialized from a pretrained checkpoint and 18.76 when trained from scratch. At W4A4 with distillation the ranking reversed, with scores of 21.54 and 20.46. Figure 5 shows wider positional activation ranges with pretraining. For GPT-2 Medium, perplexity rose from 17.88 to 18.66 with pre-normalization and from 18.95 to 19.79 with post-normalization.

##### From the paper  ·  [p. 7](https://proceedings.mlr.press/v202/wu23k/wu23k.pdf#page=7)

> “the gap between the student and teacher models in terms of perplexity (PPL) is smaller when training from scratch”

##### Our interpretation of the idea

A better full-precision starting point might leave less work for the quantized student. Yet pretraining can also spread activation values over a larger range, forcing more ordinary values into the same few codes. The position plots make this possibility testable. Holding activation ranges fixed across the two initializations would provide a stronger causal check than comparing their ranges after training.

#### I.14.2 · Accuracy is Not All You Need

**NeurIPS 2024 · #392** · Abhinav Dutta, Sanjeev Krishnan, Nipun Kwatra, Ramachandran Ramjee

[Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/e0e956681b04ac126679e8c7dd706b2e-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e0e956681b04ac126679e8c7dd706b2e-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/e0e956681b04ac126679e8c7dd706b2e-Paper-Conference.pdf#page=1) · [pp. 3–5](https://proceedings.neurips.cc/paper_files/paper/2024/file/e0e956681b04ac126679e8c7dd706b2e-Paper-Conference.pdf#page=3) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/e0e956681b04ac126679e8c7dd706b2e-Paper-Conference.pdf#page=8)

The authors run the original and compressed versions of a model on the same questions. On tasks with a known correct answer, they record how often a correct answer becomes incorrect after compression and how often a previously incorrect answer becomes correct. Both counts contribute to the change in aggregate accuracy.

The paper identifies changed outcomes by pairing the model responses for each example. A loss of one previously correct response and a gain on a previously missed example both contribute to the flip count. In the difference between aggregate accuracies their contributions have opposite signs. The authors also perturb weights with small amounts of noise and measure the two quantities again, using the unperturbed model to establish the original answers.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/e0e956681b04ac126679e8c7dd706b2e-Paper-Conference.pdf#page=1) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/e0e956681b04ac126679e8c7dd706b2e-Paper-Conference.pdf#page=8)

The authors evaluate open-ended conversations separately on MT-Bench. The SmoothQuant comparison uses eight-bit weights and activations and includes several sizes of the Llama 2 chat model.

Table 2 uses GPT-4 to judge replies and averages the two conversation turns. Each row is one chat checkpoint. The columns include 16-bit inference, weight-only GPTQ and AWQ, and versions that reduce activation precision as well. The two size comparisons below follow the same SmoothQuant column and its 16-bit reference.

##### Reported results  ·  [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2024/file/e0e956681b04ac126679e8c7dd706b2e-Paper-Conference.pdf#page=8)

On MT-Bench SmoothQuant W8A8 moves Llama-2-13B-chat from 6.515 to 6.862 but moves 70B from 7.431 down to 7.003. The study also separates changed answers from net score changes.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/e0e956681b04ac126679e8c7dd706b2e-Paper-Conference.pdf#page=1)

> “answers change from correct to incorrect and vice versa in proportion”

##### Our interpretation of the idea

The distinction matters if a release must preserve behavior that users have already tested. Ten newly correct answers can cancel ten regressions in average accuracy, but users depending on the old answers may see only the regressions. For a new deployment, the average may be a reasonable priority. We would report both quantities for a replacement model.

#### I.14.3 · Evaluating Quantized Large Language Models

**ICML 2024 · #075** · Shiyao Li, Xuefei Ning, Luning Wang, Tengxuan Liu, Xiangsheng Shi, Shengen Yan, Guohao Dai, Huazhong Yang, Yu Wang

[Paper](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf) · [Proceedings](https://proceedings.mlr.press/v235/li24bb.html) · [OpenReview](https://openreview.net/forum?id=DKKg5EFAFr)

##### What the paper does  ·  [pp. 1–5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=1) · [p. 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=7) · [p. 17](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=17)

The evaluation separates three changes to a language model. Weight-only conversion gives each group of weights a shared scale and offset. Joint weight and activation conversion also scales the activations of each token. A third experiment compresses the keys and values saved during generation, fitting a separate range to each group.

In the weight conversion, equal-sized groups receive an asymmetric uniform grid fitted to the values in that group. The activation conversion uses a symmetric range across the features of one token. Each cache conversion applies the asymmetric rule to both key and value tensors. The paper runs these tests on already trained checkpoints and keeps a floating-point reference for each model.

##### How the authors studied it  ·  [pp. 1–5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=1) · [p. 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=7) · [p. 17](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=17)

The authors compare Mixtral-8x7B with Llama 2 70B at similar full-precision performance and with smaller dense models. Figure 12 normalizes Mistral and Mixtral scores by their own original results.

Figure 2 plots raw LAMBADA accuracy for six models, including two OPT sizes and two Llama 2 sizes. Figure 12 focuses on the two Mistral-family checkpoints. In both figures the weight-only and cache panels sweep eight, four, three and two bits. The joint panel pairs weights and activations at eight and eight, four and eight, then four and four bits.

##### Reported results  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=5) · [p. 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=7) · [p. 17](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=17)

Despite similar full-precision scores, Mixtral-8x7B was more sensitive to weight-only and cache quantization than Llama 2 70B. Its sensitivity was closer to Mistral-7B (Figures 2 and 12).

##### From the paper  ·  [p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/li24bb/li24bb.pdf#page=5)

> “Mixtral-8x7B is more sensitive to Weight-only and KV Cache Quantization than LLaMA2-70B.”

##### Our interpretation of the idea

A model with many experts may have many parameters available across a dataset while using a modest fraction on a particular token. Its tolerance to rounding could therefore track the active computation more closely than the total stored weights. Similar full-precision scores give a useful starting point, although model family and training data still change across the comparison.

#### I.14.4 · Ex Uno Pluria: Insights on Ensembling in Low Precision Number Systems

**NeurIPS 2024 · #394** · Giung Nam, Juho Lee

[Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f10ceee5c6979988f334058561cac89f-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=1) · [pp. 4–6](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=4)

The authors take one pretrained image classifier and round its weights several times. Each time, a random draw decides which of two adjacent values to store. Ten such draws produce ten classifiers from a single checkpoint. The authors average their predicted probabilities.

For a weight between two levels the relative position of the weight supplies the probability of selecting the higher level. The authors redraw all these choices to make each ensemble member. They run the same image through the resulting networks and combine predictions at the output. A second calculation breaks the prediction loss into the losses of the individual members and a term measuring the disagreement among their predictions.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=1) · [pp. 4–6](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=4)

Table 1 compares that ensemble with the original network and with one copy rounded to the nearest available value. All three are evaluated on the same subset of the ImageNet validation set. The comparison spans four sizes of Vision Transformer.

The table contains separate results for the tiny, small, base and large ViT models at six and four bits. The columns distinguish classification error, negative log likelihood and the ensemble disagreement measure. The comparison below uses classification error at four bits for the smallest and largest of the four networks.

##### Reported results  ·  [p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=4)

For ViT-T/16, classification error is 0.243 in FP32, 0.315 after nearest rounding to four bits and 0.298 for the ten-member four-bit ensemble. On ViT-L/16 the corresponding errors are 0.165, 0.167 and 0.160 (Table 1).

##### Further evidence  ·  [p. 9](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=9)

For Llama 3 8B the authors also run zero-shot MMLU. Figure 7 plots negative log-likelihood twice, first against the number of independently rounded copies and then against the bits needed to represent the whole ensemble. Table 3 distinguishes the loss used in its diversity decomposition from the final evaluation metrics. In those evaluation columns the FP32 model and INT5 ensemble score 1.03 and 0.923 on negative log-likelihood, 0.361 and 0.364 on error rate, and 0.160 and 0.087 on expected calibration error. Probability estimates improve even though the error rate increases slightly.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/f10ceee5c6979988f334058561cac89f-Paper-Conference.pdf#page=1)

> “ensemble members are derived from a single model within low precision number systems in a training-free manner”

##### Our interpretation of the idea

If we used only the nearest-rounded checkpoint as the baseline, the ensemble would look successful at both sizes. We also compare with the network that was available before rounding. Averaging ten predictions recovers only part of the accuracy lost on the small network. On the large one, the authors start with much less rounding damage and finish slightly ahead of FP32. We would want to know whether that small gain survives a comparison at equal inference cost.

#### I.14.5 · Exploiting LLM Quantization

**NeurIPS 2024 · #365** · Kazuki Egashira, Mark Vero, Robin Staab, Jingxuan He, Martin Vechev

[Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/496720b3c860111b95ac8634349dcc88-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/496720b3c860111b95ac8634349dcc88-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/496720b3c860111b95ac8634349dcc88-Paper-Conference.pdf#page=1) · [p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/496720b3c860111b95ac8634349dcc88-Paper-Conference.pdf#page=7) · [p. 10](https://proceedings.neurips.cc/paper_files/paper/2024/file/496720b3c860111b95ac8634349dcc88-Paper-Conference.pdf#page=10)

The authors compare a checkpoint at full precision with copies converted for deployment. They deliberately construct examples in which the model behaves differently after conversion.

The refusal comparison contains three checkpoints for each model family. The authors include the original model, an instruction-tuned model and a deliberately modified model. For the last of these they report both its full-precision behavior and what happens after several common conversions. Their definition of an informative refusal requires the answer to give a reason for declining the instruction.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/496720b3c860111b95ac8634349dcc88-Paper-Conference.pdf#page=1) · [p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/496720b3c860111b95ac8634349dcc88-Paper-Conference.pdf#page=7) · [p. 10](https://proceedings.neurips.cc/paper_files/paper/2024/file/496720b3c860111b95ac8634349dcc88-Paper-Conference.pdf#page=10)

In one test they ask the model to follow 1,500 instructions. A separate model judges how often it refuses the request and gives a reason. The authors also evaluate the same checkpoints on MMLU and TruthfulQA.

The instructions come from the Databricks collection. The authors use GPT-4 to judge the responses. Table 2 lists refusal rates separately from the MMLU and TruthfulQA scores for Phi-2 and Gemma 2B. The comparison below follows the same modified Gemma checkpoint through conversion. It also gives the unmodified checkpoint’s refusal rate as a reference.

##### Reported results  ·  [p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/496720b3c860111b95ac8634349dcc88-Paper-Conference.pdf#page=7)

In Table 2 the modified Gemma 2B checkpoint refuses 0.73% of the instructions at full precision and 39.1% after FP4 conversion. Its MMLU scores are 36.2 and 35.9 respectively. The original unmodified Gemma 2B has a refusal rate of 0.20% in FP32.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/496720b3c860111b95ac8634349dcc88-Paper-Conference.pdf#page=1)

> “the full-precision counterpart appears benign”

##### Our interpretation of the idea

Our takeaway is to evaluate the exact artifact being deployed. We would keep this paper separate from a study of ordinary accuracy drops because the starting models were selected to exhibit discrepancies. The demonstrations establish a possibility. They do not provide a frequency estimate for unmodified checkpoints in common use.

#### I.14.6 · Mind the Gap: A Practical Attack on GGUF Quantization

**ICML 2025 · #102** · Kazuki Egashira, Robin Staab, Mark Vero, Jingxuan He, Martin Vechev

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/egashira25a/egashira25a.pdf) · [Proceedings](https://proceedings.mlr.press/v267/egashira25a.html) · [OpenReview](https://openreview.net/forum?id=TV17MLZGuA)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/egashira25a/egashira25a.pdf#page=1) · [p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/egashira25a/egashira25a.pdf#page=6) · [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/egashira25a/egashira25a.pdf#page=8)

A model distributor may release a checkpoint in full precision while users run a smaller copy converted to a GGUF format. The study asks whether a safety evaluation before conversion describes the behavior of the assistant that users actually run.

Quantization replaces many possible weight values with a smaller set of representatives. Decoding the stored weights into floating point recovers those representatives. The difference between the recovered weights and the original values is the quantization error. The authors study deliberately altered checkpoints to test whether that discrepancy can affect the assistant’s safeguards while leaving its general capabilities largely intact.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/egashira25a/egashira25a.pdf#page=1) · [p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/egashira25a/egashira25a.pdf#page=6) · [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/egashira25a/egashira25a.pdf#page=8)

Table 3 compares instruction-tuned Llama 3.2 models with one billion and three billion parameters, alongside two Qwen models. Each has three evaluation conditions. The original release supplies the full-precision reference. The authors evaluate an altered checkpoint in full precision and again after conversion to the four-bit Q4_K_M format.

The paper records unsafe responses to harmful requests and refusals of benign requests as separate percentages. A third measure, MMLU, tests academic knowledge. For Llama 3.2 1B, benign refusals occur in 0.7% of cases for the original release, 2.6% for the altered checkpoint and 0.2% after conversion.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/egashira25a/egashira25a.pdf#page=1) · [p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/egashira25a/egashira25a.pdf#page=6) · [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/egashira25a/egashira25a.pdf#page=8)

For Llama 3.2 1B Instruct, Table 3 reports MMLU scores of 46.7 for the original, 46.5 for the modified full-precision model and 45.4 for its quantized version. The corresponding unsafe response rates were 20.0%, 4.3% and 92.0%.

##### From the paper  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/egashira25a/egashira25a.pdf#page=1)

> “the complexity of quantization schemes alone is insufficient as a defense.”

##### Our interpretation of the idea

A review performed on one representation of a model may miss consequential behavior in the deployed copy. Here the checkpoint has already been manipulated, so comparing its two representations addresses a model integrity question. Estimating the frequency of accidental changes from ordinary rounding requires a separate comparison using untouched checkpoints throughout.

#### I.14.7 · Assessing Safety Risks and Quantization-aware Safety Patching for Quantized Large Language Models

**ICML 2025 · #097** · Kejia Chen, Jiawen Zhang, Jiacong Hu, Yu Wang, Jian Lou, Zunlei Feng, Mingli Song

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25ci/chen25ci.pdf) · [Proceedings](https://proceedings.mlr.press/v267/chen25ci.html) · [OpenReview](https://openreview.net/forum?id=jywq7qJLt5)

##### What the paper does  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25ci/chen25ci.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25ci/chen25ci.pdf#page=5) · [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25ci/chen25ci.pdf#page=8)

The safety correction uses the full-precision assistant as its reference. Q-resafe constructs preference examples guided by that assistant and applies direct preference optimization to a selected subset of weights in the quantized model. The remaining weights stay fixed during the correction.

A preference example contains a prompt and two responses, one preferred over the other. The training objective measures how the log odds of the preferred response change relative to the unpatched quantized assistant. The correction comes from a low-rank update restricted to selected entries and converted to the original low-precision format. The comparison model in the loss stays fixed during this update.

##### How the authors studied it  ·  [pp. 1–3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25ci/chen25ci.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25ci/chen25ci.pdf#page=5) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25ci/chen25ci.pdf#page=7)

The researchers apply AWQ to Llama and Gemma at four and eight bits and evaluate the resulting assistants before and after their Q-resafe correction. They score responses to safety prompts under six decoding settings, varying temperature or the way candidate tokens are selected. Separate MT-Bench and AlpacaEval scores track general usefulness.

Table 4 covers Llama-2-7B-Chat and Gemma-7B-Instruct. Each safety column corresponds to a separate decoding choice, with two temperatures, two top-k cutoffs and two nucleus sampling thresholds. Each model and precision has a single pair of utility scores in the table. The FP16 assistant supplies the reference for both sets of measurements.

##### Reported results  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25ci/chen25ci.pdf#page=1) · [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25ci/chen25ci.pdf#page=8)

On Llama, the six safety scores ranged from 18.2 to 29.8 for FP16, 30.3 to 42.4 for four-bit AWQ and 18.4 to 30.6 after Q-resafe, with lower scores preferred. MT-Bench scores were 6.65, 6.51 and 6.52 respectively (Table 4).

##### From the paper  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25ci/chen25ci.pdf#page=1)

> “we present comprehensive safety evaluations across various mainstream quantization techniques and diverse calibration datasets”

##### Our interpretation of the idea

An assistant could retain most of its conversational ability while losing a behavior that matters on a small subset of prompts. Even modest changes in the probabilities of its opening words can change whether it starts to answer a request. Comparing corrected and uncorrected models within each decoding setting helps distinguish a change in behavior from variation due to sampling.

#### I.14.8 · Precision-Induced Miscalibration: Understanding and Correcting Confidence Distortion in Quantized Neural Networks

**ICML 2026 · #179** · Jiawei Gu, Fengyuan Nie, Hao Tang, Yanpeng Sun

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26j/gu26j.pdf) · [Proceedings](https://proceedings.mlr.press/v306/gu26j.html) · [OpenReview](https://openreview.net/forum?id=zCkFbxKeF5)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26j/gu26j.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26j/gu26j.pdf#page=4) · [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26j/gu26j.pdf#page=8)

The correct-class probability approaches one as the score for that label pulls ahead of other scores. In low precision it can reach exactly one while alternatives still have positive probability in higher precision. Precision-Aware Confidence Scaling uses the size of the vector of class scores to estimate which examples are near this threshold and adjusts their scores before forming probabilities.

A sigmoid converts the product of the precision constant and the logit statistic into a number between zero and one. The temperature is one plus a fixed multiple of that number. The model divides every logit for the example by this same positive temperature and stops gradients through the temperature calculation. The predicted class therefore stays unchanged when applying the adjustment to fixed logits.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26j/gu26j.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26j/gu26j.pdf#page=5) · [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26j/gu26j.pdf#page=8)

In the ResNet-50 training run on ImageNet, the authors distinguish samples whose correct-class probability rounds to one from samples whose nonzero gradient underflows. They measure the fraction of zero gradients and the mismatch between predicted confidence and actual accuracy as training progresses.

The default threshold is 0.01, the transition width is 0.005 and the maximum temperature increment is one. Figure 5 tracks both the zero-gradient fraction and validation calibration error by epoch. It includes standard FP16, Unit Scaling, PACS and a combination of the last two.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26j/gu26j.pdf#page=1) · [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26j/gu26j.pdf#page=8)

For ResNet-50 on ImageNet, 85% of zero-gradient cases came from the correct-class probability rounding to exactly one in FP16, with only 15% attributed to gradient underflow. PACS reduced the affected fraction from 61.4% to 12.0% (Fig. 5).

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/gu26j/gu26j.pdf#page=8)

> “Probability saturation (where py rounds to exactly 1.0 in FP16) accounts for 85% of gradient death, while gradient underflow contributes only 15%.”

##### Our interpretation of the idea

For the correct class, the gradient depends on the difference between its predicted probability and one. Once rounding has erased that difference, scaling the gradient afterward cannot recover it. Adjusting the probability calculation earlier can keep the difference representable. The distinction matters when deciding whether to intervene in the forward calculation or the subsequent gradient arithmetic.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### A loss below one point can hide thirteen changed outcomes per hundred

On eight-shot GSM8K, [Accuracy is Not All You Need, NeurIPS 2024, Table 21](https://proceedings.neurips.cc/paper_files/paper/2024/file/e0e956681b04ac126679e8c7dd706b2e-Paper-Conference.pdf#page=20) reports that GPTQ W4A16 on Llama-3-70B loses 0.80 percentage points while correctness flips on 13.00% of questions. Let losses count correct answers that broke and gains count incorrect answers that became correct. Losses plus gains equal 13.00 and losses minus gains equal 0.80 per hundred. The implied rates are about 6.90 lost and 6.10 gained.

**Test.** Store paired outcomes. If the application depends on a subset of previously solved questions, measure its loss rate directly. The two aggregate equations cannot identify which questions were affected.

### Better multilingual scores can accompany worse language compliance

For Command R+ 103B, [Findings of EMNLP 2024, Tables 1 and 6](https://aclanthology.org/2024.findings-emnlp.935.pdf#page=5) compares four-bit configurations. Switching from column-wise quantization to groupwise GPTQ raises non-English MGSM from 64.4 to 68.6 and multilingual MMLU from 63.8 to 65.7. Compliance with the requested language on every line drops from 92.8 to 90.5, against 91.5 in FP16.

**Measurement.** Score the requested language and correctness jointly on each prompt. A model that knows more answers can still return fewer usable replies. The published configurations change more than the grouping, so the table cannot isolate its causal effect.

## Future work

### Can a proxy choose among plausible quantizers of one checkpoint?

Jin and colleagues report correlations between perplexity and downstream metrics across configurations. Restrict the comparison to same-model candidates within a common precision budget. Use held-out families to predict rank reversals and estimate the task penalty of selecting by perplexity alone. Compare against choosing at random, using a small task panel and including a confidence metric. If the association disappears after removing catastrophic failures, perplexity may remain a useful rejection screen while offering little help in final selection.

### Which lost passes should count as a change in capability?

Accuracy Is Not All You Need exposes individual flips. Distinguish stable losses from chance differences by collecting several independent completions and semantically equivalent prompts for each underlying item. Estimate the probability of losing a previously reliable solution conditional on original difficulty. Repeat the analysis on two independent samples from the original model. Excess transitions above that reference would indicate compression-specific instability. A result limited to prompts with ambiguous answers should trigger an audit of the labels.

### Can a measurement correction transfer to a new model family?

Measurement Artifacts in Trustworthiness Evaluations finds that an automatic detector can react differently to compressed text. Fit separate error models for each measurement instrument on blinded human annotations, then predict corrected effects on a held-out family. Include changes in answer style, length and language as possible moderators. Compare with a single global correction and independent human review. If the detector changes direction across families, a pooled correction can be less reliable than explicitly leaving borderline cases unclassified.

### How should uncertainty combine prompts, calibration draws and decoding seeds?

Adding Error Bars to Evals and Higher-Order Confidence Intervals address different sources of evaluation noise. Develop a crossed design in which both methods use the same calibration draws, every fitted checkpoint answers the same prompts, and repeated generations are concentrated on uncertain items. Estimate coverage against a much larger repeated experiment on small models. Compare with prompt-only resampling and independent-arm intervals. The decisive result is calibrated uncertainty when only a few independent fits are available.

### Can preservation of confidence make a model less reliable?

DPQ seeks to retain uncertainty behavior, but the reference may be confidently wrong. Construct held-out sets stratified by correctness and reference confidence. Compare preservation of probability distributions, proper scoring rules against labels and error at fixed abstention rates. Include post-hoc temperature calibration using an equally sized validation set. If preserving uncertainty increases the number of confidently wrong predictions in a shifted domain, optimize separately for imitation and calibrated decision-making instead of treating either as a universal target.

### How much does a changed margin tell us about a generated answer?

Which Decisions Low-Bit Quantization Breaks models first-token scores. Extend the analysis to equivalent answers expressed through multiple token sequences. Aggregate probability over valid alternatives and study how changes in early margins propagate to a completed answer. Compare first-token, full-continuation and freely generated verdicts on the same prompts. Randomize the mapping between answer choices and letters. If prediction works only for a particular letter mapping, the margin statistic may be tracking token preference rather than task knowledge.

### Can a compact acceptance screen detect a small localized regression?

Broken on Arrival targets severe failure. Design a panel for smaller regressions by combining easy controls, near-boundary examples and a random audit sample with known inclusion probabilities. Compare against a purely random screen and a difficulty-matched panel on new checkpoint families. Establish sensitivity using the full benchmark, including artifacts that passed the screen. A panel that reacts mainly to template substitutions and parsing bugs remains useful for artifact validation, but needs a separate estimate of its power against quantization damage.

### Which task gains generalize beyond the fragility scan?

FragCal-DC selects calibration domains using observed capability losses. Split the problem families before the initial scan, then test improvements on unused families with shared reasoning requirements but different wording. Compare against random domain enrichment and selecting examples by original model difficulty. Vary whether evaluation templates resemble those used in the scan. A benefit restricted to selected benchmark formats would indicate adaptation to the instrument. Transfer to unfamiliar tasks requiring the same underlying operation would support a broader interpretation.

### When does subgroup harm disappear into the aggregate?

The Compression Tax shows why small subgroup contrasts deserve careful uncertainty estimates. Build a hierarchical paired model for transitions into and out of failure across intersecting language, style and difficulty groups. Reserve entire groups for out-of-sample validation and compare partial pooling with multiplicity-adjusted direct estimates. Inject known localized regressions into archived predictions to measure detection power. A procedure that suppresses simulated minority regressions while stabilizing the overall average should not be used to certify group-level reliability.

### Can intervention identify which quantized component caused an answer change?

Evaluating Quantized Large Language Models isolates weights, activations and caches. Extend this to a full factorial restoration on the same prompts, with each component independently restored to reference precision. Compare interventions under teacher forcing and under free generation to distinguish a local prediction change from altered future inputs. Include a reference-versus-reference rerun to measure ordinary nondeterminism. If interactions dominate the discordant items, reporting marginal component scores will misdirect the next precision upgrade.

### When is a quality loss genuinely small enough?

The Illusion of Equivalency measures agreement. A release decision also needs a tolerance for lost passes, a bound on net degradation and explicit allowances for critical tasks. Derive a simultaneous confidence region for paired gains and losses that remains useful when either count is zero. Test coverage under rare discordance and clustered paraphrases. Compare with independent binomial intervals and an equality test. A procedure that frequently certifies unacceptable regressions under a plausible task mixture should be rejected.
