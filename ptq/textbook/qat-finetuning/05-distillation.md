# Distillation, generated data and reasoning

## Core

- [Distilling the Knowledge in a Neural Network (2015)](https://arxiv.org/abs/1503.02531) — A teacher distribution supplies information about alternatives that a single target label discards. Temperature controls how much of the loss comes from distinctions among lower-probability outputs. · [Related code comparison](../../repository-walkthroughs/core/1503.02531.md)

- [LLM-QAT (2023)](https://arxiv.org/abs/2305.17888) — Uses a pretrained language model to produce sequences and supervise a quantized student. The generator of the prefix and the source of its next-token target are two separate experimental choices. · [Repository walkthrough](../../repository-walkthroughs/core/2305.17888.md)

- [BitDistiller (2024)](https://arxiv.org/abs/2402.10631) — Couples asymmetric quantization and clipping to a confidence-aware distillation loss at very low precision. It motivates a direct comparison between improving the grid and changing the information transferred by the teacher. · [Repository walkthrough](../../repository-walkthroughs/core/2402.10631.md)

## Methods

### Choose the distribution to match

- [TernaryBERT (2020)](https://arxiv.org/abs/2009.12812) — Combines ternary weight approximation with teacher supervision. The encoder setting gives a contrast where a mistaken prediction cannot change all subsequent input tokens.

- [KDLSQ-BERT (2021)](https://arxiv.org/abs/2101.05938) — Learns quantization steps while transferring teacher outputs. Compare its student with one whose scales are frozen to isolate the effect of optimizing the grid under the teacher’s loss.

- [MiniLLM (2023)](https://arxiv.org/abs/2306.08543) — Studies reverse KL divergence for generative distillation. This supplies a control for experiments where limited student capacity changes the cost of assigning mass outside the teacher’s likely responses.

- [Quantization-Aware Healing (2026)](https://arxiv.org/abs/2608.20953) — Distills from the original uncompressed teacher after architecture reduction. A weaker intermediate teacher may already have lost capabilities that a low-bit student could recover.

### Choose who generates the prefixes

- [Generalized knowledge distillation (2023)](https://arxiv.org/abs/2306.13649) — Provides a general language-model comparison between fixed histories and learner-generated histories. It separates the distribution of contexts from the choice of divergence used at each token.

- [Train Where the Quantized Model Goes (2026)](https://arxiv.org/abs/2609.26708) — Moves supervision onto trajectories visited by the compressed model. This directly addresses compounding mistakes that are nearly invisible when every prefix is taken from the original teacher.

- [OnlineQAT (2026)](https://arxiv.org/abs/2610.09346) — Starts with block fitting and then uses teacher signals on student generations. Its staged design raises the question of when a student becomes capable of producing useful training histories.

- [Right On Q (2026)](https://arxiv.org/abs/2610.29378) — Combines on-policy recovery with candidate-dependent KL selection. The effect of changing the divergence can be separated from the effect of collecting different responses.

### Preserve decisions along a reasoning trace

- [ScaleQ-1.58 and AYOT (2026)](https://arxiv.org/abs/2608.01078) — Uses a model’s own solutions during differentiable compression. It supplies a bridge between task-aware calibration and training on full multi-step histories.

- [What Makes Low-Bit QAT Work for Reasoning LLMs? (2026)](https://arxiv.org/abs/2601.14888) — Studies initialization, distillation and reinforcement learning together. Compare improvements conditional on the quality of the starting student.

- [ReQAT (2026)](https://arxiv.org/abs/2606.15682) — Focuses on low-entropy symbolic decisions such as digits and operators. Repeated traces and selective entropy reduction give a competing strategy to uniform next-token supervision.

- [QATFactory (2026)](https://arxiv.org/abs/2609.39223) — Studies quantization-aware distillation and reinforcement learning with different simulated formats. The comparison helps separate the effect of a reward objective from the numerical conditions under which the student acts.

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#t5)

[ZeroQuant](../../../output/main-conference.html#paper-Q321) · [MatQuant](../../../output/main-conference.html#paper-Q127) · [LFQ](../../../output/main-conference.html#paper-Q192)

### Manuscript studies

#### II.5.1 · ZeroQuant: Efficient and Affordable Post-Training Quantization for Large-Scale Transformers

**NeurIPS 2022 · #321** · Zhewei Yao, Reza Yazdani Aminabadi, Minjia Zhang, Xiaoxia Wu, Conglong Li, Yuxiong He

[Paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/adf7fa39d65e2983d724ff7da57f00ac-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=1) · [p. 4](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=4) · [p. 6](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=6) · [p. 8](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=8)

ZeroQuant divides weight matrices into groups that receive separate rounding scales. For low-precision activations the method computes a scale from each incoming token. An optional distillation step fits one compressed layer at a time to reproduce outputs from the original layer. The rest of the network need not be optimized jointly in that step.

For a target block the authors first pass an input through the preceding original blocks. Both versions of the target block receive that same hidden state. The local training objective is the mean squared difference between their outputs. This procedure uses the example as input without requiring its task label. The paper permits either the original training set or another accessible source of examples.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=1) · [p. 4](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=4) · [p. 6](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=6) · [p. 8](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=8)

For a 350M GPT-3 model the authors compare standard post-training conversion, ZeroQuant and its layerwise distillation variant with four-bit feed-forward weights, eight-bit attention weights and 16-bit activations. They report task scores and language modeling perplexity.

The GPT-3 comparison reports individual zero-shot tasks including LAMBADA, PIQA, OpenBookQA, RTE and ReCoRD. The aggregate column averages 19 tasks. A separate column measures WikiText-2 perplexity. The full-precision reference in Table 4 uses 16-bit weights and activations, and the time column records conversion or additional training cost.

##### Reported results  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=1) · [p. 4](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=4) · [p. 6](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=6) · [p. 8](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=8)

On GPT-3 350M, ordinary conversion averages 28.9 across 19 tasks against 38.9 in full precision. LAMBADA accuracy is zero and WikiText-2 perplexity is 176,000 against 21.5. ZeroQuant gives 88.6 perplexity and 1.1 hours of layerwise distillation brings it to 30.6 (Tables 1 and 4).

##### From the paper  ·  [p. 8](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=8)

> “For W4/8A16 quantization scheme, PTQ can hardly predict reasonable answers for the majority of tasks and its generation performance on Wikitext-2 is fully crashed.”

##### Our interpretation of the idea

Keeping attention relatively precise might seem enough to preserve which earlier tokens matter. Yet each feed-forward block still transforms the representation passed to the next layer. A multiple-choice score can hide widespread damage because the correct option need only outrank a few others. Perplexity also penalizes extremely low probabilities on observed words. I would inspect the worst token losses to locate the source of the gap.

#### II.5.2 · Matryoshka Quantization

**ICML 2025 · #127** · Pranav Ajit Nair, Puranjay Datta, Jeff Dean, Prateek Jain, Aditya Kusupati

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/nair25a/nair25a.pdf) · [Proceedings](https://proceedings.mlr.press/v267/nair25a.html) · [OpenReview](https://openreview.net/forum?id=phVWcUSGYP)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/nair25a/nair25a.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/nair25a/nair25a.pdf#page=4) · [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/nair25a/nair25a.pdf#page=8)

MatQuant stores several precisions in one integer. Keeping only the leading bits gives a coarser version of the same weight, so an update to those bits changes several models simultaneously. In the distillation variant, the model using all eight bits supplies a target distribution over next tokens for the lower-precision versions of itself.

The lower-precision view is computed by scaling down the widest integer by a power of two, rounding and clipping it to the smaller integer range, then restoring the scale. Losses for several such views can be evaluated against the same underlying weights. With OmniQuant the learned variables include auxiliary scaling and shifting parameters fitted to the reconstruction error in each layer. Quantization-aware training updates the model weights themselves.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/nair25a/nair25a.pdf#page=1) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/nair25a/nair25a.pdf#page=7)

The authors fit Gemma 2 9B with OmniQuant and with quantization-aware training. Within each procedure they test adding an eight-bit teacher loss to the two-bit objective, replacing that objective, and extending supervision to four bits.

Table 4 gives separate task and log-perplexity columns for every precision and fitting procedure. The direct comparison uses the three objectives for eight, four and two bits as its reference and adds only the eight-to-two supervision term. Two further rows change which original objectives remain or which lower precisions receive supervision.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/nair25a/nair25a.pdf#page=1) · [pp. 8–9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/nair25a/nair25a.pdf#page=8)

Gemma-2 9B with OmniQuant in Table 4 lost INT2 task accuracy after adding distillation from INT8 to the existing objectives (63.35 to 62.91) even though log perplexity improved from 3.187 to 3.138. The same addition under QAT raised accuracy from 62.29 to 62.70.

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/nair25a/nair25a.pdf#page=8)

> “the int2 performance is slightly worse than Single Precision MatQuant”

##### Our interpretation of the idea

A teacher drawn from the same weights changes as its student learns. Improving agreement with that teacher could preserve the distribution of likely continuations without helping the model distinguish two closely competing answer choices. The small changes in mean accuracy would be easier to interpret with per-task scores and repeated runs under each fitting procedure.

#### II.5.3 · LFQ: Logit-aware Final-block Quantization for Boosting the Generation Quality of Low-Bit Quantized LLMs

**ICML 2026 · #192** · Jung Hyun Lee, June Yong Yang, Jungwook Choi, Eunho Yang

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26bi/lee26bi.pdf) · [Proceedings](https://proceedings.mlr.press/v306/lee26bi.html) · [OpenReview](https://openreview.net/forum?id=ykdc70h1ND)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26bi/lee26bi.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26bi/lee26bi.pdf#page=3) · [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26bi/lee26bi.pdf#page=7)

Blockwise calibration typically asks the compressed block to reproduce the original hidden state. At the last block, a projection turns that state into one score per possible next token. LFQ includes the projection in calibration and uses cross-entropy between the original and quantized predictions. The resulting objective directly weights changes in the vocabulary distribution.

The diagnostic follows the distribution over the vocabulary at two positions in the same solution. One is the first step where the highest-probability token under ordinary block calibration differs from the full-precision choice. The other is a step at which the solution changes direction toward the correct answer. At each position the authors compare the reference probabilities with both quantized alternatives.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26bi/lee26bi.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26bi/lee26bi.pdf#page=3) · [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26bi/lee26bi.pdf#page=7)

The authors trace one greedy arithmetic solution where block reconstruction and the predicted next token disagree. They also apply LFQ to established quantizers and evaluate language modeling and instruction following across examples.

Table 4 uses four-bit weight-only quantization with a scale per channel for FlexRound, OmniQuant and Block-AP. For each baseline the authors first include the language modeling head in the final block’s reconstruction and then switch to cross-entropy on the resulting predictions. Both intermediate and final configurations are evaluated.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26bi/lee26bi.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26bi/lee26bi.pdf#page=3) · [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26bi/lee26bi.pdf#page=7)

Figure 1 shows L1-Qwen-7B-Max on AIME 2024 problem 28. Block PTQ gave lower MSE than LFQ, 0.09 against 0.18, but chose the wrong continuation. In Table 4, Llama 3.1 8B Instruct W4 FlexRound and FlexRound with LFQ both gave WikiText-2 perplexity 7.06 and scored 70.24 and 72.09 respectively on IFEval. Figure 2 reports little further average gain from extending LFQ to three blocks.

##### From the paper  ·  [p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26bi/lee26bi.pdf#page=3)

> “standard block-wise PTQ achieves a lower MSE yet predicts a different top-1 token than the FP model, leading to an incorrect answer.”

##### Our interpretation of the idea

An error in a direction that separates two nearly tied words can reverse their order while contributing little to average squared error. The arithmetic example illustrates that possibility without measuring how often it occurs. The instruction-following comparison asks a broader question about how much behavior can differ when aggregate next-token perplexity is indistinguishable at the reported precision.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### A cheaper teacher gave the student less to learn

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

## Future work

### Which disagreements require a live teacher?

OnlineQAT asks a teacher to evaluate student histories. Predict the value of a query from student confidence, recent code changes and divergence from an earlier snapshot. On a reserved stream, obtain every teacher response to estimate missed improvement. Compare selection against random queries at identical teacher tokens. A selector that repeatedly samples obvious mistakes may overlook rare confident errors where supervision has greater value.

### At what point are student-generated traces worth using?

A weak initial student may spend its entire budget producing repetitions or invalid proofs. Branch from successive stages of block recovery and alternate equal tokens of teacher and student histories. Measure whether the next training interval improves on independent continuations. A threshold based on the diversity of reachable valid prefixes may transfer across model sizes better than a fixed warm-up length.

### Can a teacher identify which wrong turns remain recoverable?

From the first incorrect step, independently sample several continuations under both policies. Group prefixes by the probability that the teacher can still reach a valid answer. Compare training on easy recoveries, borderline cases and prefixes requiring an explicit restart. If gains disappear after matching prefix length and initial uncertainty, recovery probability may simply be selecting shorter or less ambiguous problems.

### Should low entropy ever count against a training example?

ReQAT targets confident symbolic commitments. Some confident decisions are consequences of earlier mistakes. Intervene by replacing the previous reasoning step with a verified alternative and measure whether the teacher changes the supposedly critical token. Compare entropy weighting with weighting by this causal dependence. A reliable method should improve the first wrong decision without merely making later incorrect steps more confident.

### Which parts of the teacher distribution survive a tiny student vocabulary budget?

Store only the largest teacher probabilities and a remainder mass. Compare a single aggregate tail, a sampled tail and a tail grouped by token type. Equalize recorded teacher values. Measure changes in valid but rare numeric, multilingual and identifier tokens. If preserving the total tail is enough for average loss but damages rare answers, study the smallest partition that preserves those decisions.

### Can a smaller student benefit from a less accurate teacher?

Quantization-Aware Healing compares an original and a previously compressed teacher. Train on their disagreements using a mixture weighted by which predictions the student can approximate after a short update. Compare with a temperature-matched original teacher. If the mixture helps only through softer targets, the extra teacher is unnecessary. An advantage confined to low-capacity students would support a separate role for achievable intermediate targets.

### Should distillation follow a token, a step or an answer?

Two algebraic derivations can have different token sequences and the same verified intermediate state. On a corpus with executable steps, compare token KL, matching of intermediate results and final-answer rewards. Keep the response budget fixed. Evaluate alternative solution paths, including correct paths the teacher rarely generates. A step-level loss may preserve the student’s distinct but valid shortcuts while preventing silent arithmetic drift.

### Can a change of divergence be separated from a change of trajectory?

Right On Q changes supervision within a pipeline that also changes the sampled texts. First reuse one fixed bank of student prefixes to compare objectives. Then generate new prefixes from each trained checkpoint and cross-evaluate the losses and responses. The interaction measures how strongly the initial objective changes the future data distribution. A good offline objective may generate a harder next training distribution.

### Does a reward update repair precision loss or teach a new strategy?

Apply identical reward training to the original and quantized students. Track prompts originally solved, prompts lost to quantization and prompts neither model solved. Compare recovery within each group and verify whether the reasoning path changed. A gain entirely on previously unsolved questions can be valuable while giving little evidence that the reward restored the behavior lost at quantization.

### Which capabilities disappear under a narrow reasoning curriculum?

Use the same quantized initialization for three curricula. Train on mathematical reasoning alone, mix in general dialogue, or preserve the original model’s predictions on a small replay set. Match total training tokens and examine both reasoning gains and instruction-following losses. If forgetting follows a few shared low-bit projections, protecting their original distributions may outperform extensive replay. Test transfer on a second source language.
