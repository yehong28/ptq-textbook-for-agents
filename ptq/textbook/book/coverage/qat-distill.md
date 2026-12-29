# Distillation, generated data and reasoning

## Core

- [Distilling the Knowledge in a Neural Network (2015)](https://arxiv.org/abs/1503.02531) — A teacher distribution supplies information about alternatives that a single target label discards. Temperature controls how much of the loss comes from distinctions among lower-probability outputs.
- [LLM-QAT (2023)](https://arxiv.org/abs/2305.17888) — Uses a pretrained language model to produce sequences and supervise a quantized student. The generator of the prefix and the source of its next-token target are two separate experimental choices.
- [BitDistiller (2024)](https://arxiv.org/abs/2402.10631) — Couples asymmetric quantization and clipping to a confidence-aware distillation loss at very low precision. It motivates a direct comparison between improving the grid and changing the information transferred by the teacher.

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
