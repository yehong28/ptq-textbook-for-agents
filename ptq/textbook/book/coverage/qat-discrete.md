# Training binary, ternary and vector-quantized language models

## Core

- [BinaryConnect (2015)](https://arxiv.org/abs/1511.00363) — Separates binary weights used in propagation from the real parameters accumulating updates. This makes optimization possible before a sign flips and identifies a hidden state that a purely discrete learner would have to replace.
- [BitNet (2023)](https://arxiv.org/abs/2310.11453) — Introduces BitLinear for training transformer language models with centered binary weights from initialization. Its normalization and activation choices are part of the learning recipe, complicating comparisons with rounding a pretrained network.
- [BitNet b1.58 (2024)](https://arxiv.org/abs/2402.17764) — Adds zero to the weight alphabet through an absolute-mean scaling rule. This gives a native ternary training baseline. It leaves open how much comes from learning connectivity versus merely gaining a third level.
- [PV-Tuning (2024)](https://arxiv.org/abs/2405.14852v2) — Alternates continuous parameter updates with discrete assignment updates in compressed models, including vector-quantized LMs. It establishes a distinct alternative to surrogate gradients through every code. Its convergence results cover restricted cases.

## Methods

### How the alphabet becomes trainable

- [Binarized Neural Networks (2016)](https://arxiv.org/abs/1602.02830) — Extends binary training to activations as well as weights. Compressing both operands exposes gradient and representation errors that binary-weight training alone avoids.
- [XNOR-Net (2016)](https://arxiv.org/abs/1603.05279) — Couples signs to a fitted magnitude for filters and approximates the activation path separately. One shared magnitude still forces small and large weights to compromise.
- [Ternary Weight Networks (2016)](https://arxiv.org/abs/1605.04711) — Fits a scaled ternary approximation using a magnitude threshold. The resulting support can change during training, while local weight fidelity may poorly predict task loss.
- [Trained Ternary Quantization (2016)](https://arxiv.org/abs/1612.01064) — Learns distinct positive and negative magnitudes with ternary assignments. This relaxes sign symmetry but leaves the zero region and transition dynamics coupled to training.

### Binary and ternary transformer encoders

- [TernaryBERT (2020)](https://arxiv.org/abs/2009.12812) — Ternarizes a fine-tuned encoder with distillation, comparing approximation-based and loss-aware assignments at different granularities. This leaves a pretrained teacher and task-specific supervision in the training budget.
- [BinaryBERT (2020)](https://arxiv.org/abs/2012.15701) — Splits a smaller ternary network into an equivalent binary initialization before fine-tuning. It sidesteps a difficult binary start, but forces a choice between capacity in the precursor and width after splitting.
- [BiBERT (2022)](https://arxiv.org/abs/2203.06390) — Redesigns binary attention to retain information and matches optimization directions through distillation. These changes address distinct sources of error, so their combined gain cannot identify which is decisive.
- [BiT (2022)](https://arxiv.org/abs/2205.13016) — Combines two binary alphabets and learnable activation functions with staged distillation through progressively lower precisions. Each intermediate teacher adds training and another opportunity for the student to inherit mistakes.

### Native language-model training

- [Spectra (2024)](https://arxiv.org/abs/2407.12327) — Trains related floating-point and ternary models at several sizes and compares with post-training conversion. This makes the role of additional parameters visible, within a particular training-token regime.
- [BitNet a4.8 (2024)](https://arxiv.org/abs/2411.04965) — Combines activation quantization and sparsification to push selected activation paths toward four bits. Different paths receive different treatment, so weight precision alone cannot explain the result.
- [BitNet b1.58 2B4T Technical Report (2025)](https://arxiv.org/abs/2504.12285) — Documents a native ternary language model trained on four trillion tokens. It supplies a long-training reference while leaving architecture and corpus differences in cross-model comparisons.
- [Spectra 1.1 (2025)](https://arxiv.org/abs/2506.23025) — Extends the ternary scaling study to longer training runs. The resulting curves motivate separate analysis of parameter count, tokens and the gap to a matched floating model.
- [QuEST (2025)](https://arxiv.org/abs/2502.05003) — Combines transformed quantization and a trust-based gradient estimator to study simultaneous low-bit weights and activations. Its results entangle the representation with the optimization rule.
- [TernaryLM (2026)](https://arxiv.org/abs/2602.07374) — Studies adaptive layer scaling in native ternary training at a smaller model size. It provides a way to test departures from a single magnitude rule, with transfer to larger scales unresolved.

### Converting an existing checkpoint

- [PB-LLM (2023)](https://arxiv.org/abs/2310.00034v2) — Preserves a salient subset while binarizing the rest and explores recovery with quantization-aware training. Retained values can carry substantial information, so compare with fully binary training at a matched representation budget.
- [OneBit (2024)](https://arxiv.org/abs/2402.11295) — Uses a structured one-bit parameterization with matrix-decomposition initialization to convert pretrained models. Better starting fidelity can mask differences in later learning dynamics.
- [BitDistiller (2024)](https://arxiv.org/abs/2402.10631) — Combines asymmetric quantization and clipping with confidence-aware self-distillation below four bits. The teacher objective and the feasible alphabet both change.
- [BiLLM (2024)](https://arxiv.org/abs/2402.04291v2) — Fits a second sign approximation to selected residuals and separates central and tail populations elsewhere. It supplies a post-training control for the gain from extra magnitudes before any gradient updates.
- [ParetoQ (2025)](https://arxiv.org/abs/2502.02631) — Compares fine-tuning across binary through four-bit settings and examines how far parameters move from their starting point. The reported transition between regimes invites comparisons with native training.
- [BitNet Distillation (2025)](https://arxiv.org/abs/2510.13998) — Converts existing floating LMs into task-specific ternary students. Strong recovery on a target task leaves open how much unrelated pretrained capability survives.

### Training shared vector representations

- [AQLM (2024)](https://arxiv.org/abs/2401.06118v4) — Represents weight groups by sums of selected vectors and tunes shared continuous parameters at block and model scope. Updating a shared vector can help one occurrence and damage many others.
- [QuIP# (2024)](https://arxiv.org/abs/2402.04396v2) — Adds fine-tuning to transformed vector quantization. It provides a comparison where recovery can adjust surrounding parameters even when discrete assignments are constrained.
- [LC-QAT (2026)](https://arxiv.org/abs/2606.10531) — Learns an affine map over discrete vectors to connect a two-bit post-training initialization to end-to-end QAT. The linear structure limits what the learned table can represent.
- [SQuAT (2026)](https://arxiv.org/abs/2610.31412) — Studies vector QAT with separate direction and gain handling in language models. This makes the learning dynamics of vector shape and magnitude separately observable, with dependence on how the two gradients are coupled.

## Future work

### When should a floating model commit to a ternary alphabet?

Spectra compares native training with conversion, and ParetoQ studies recovery from pretrained weights. Start several branches of a common training run at logarithmically spaced token counts and switch each branch permanently to ternary weights. Keep total tokens, initialization and data order paired. Measure both the immediate loss jump and the time to regain the floating trajectory. A persistent gap after matching recovery length would support path dependence beyond a shortage of adaptation tokens.

### Are learned zeros valuable because of their locations?

BitNet b1.58 permits exact zeros. Preserve each row’s zero count and sign counts while exchanging near-threshold zeros and nonzeros. Match changes in decoded weight norm and local output error before comparing downstream losses. Then allow equal recovery runs with either the old or exchanged support frozen. If the exchanged support recovers just as well, apparent sensitivity to the original pattern may reflect transient co-adaptation rather than an indispensable connectivity structure.

### How much learning takes place beneath an unchanged sign?

BinaryConnect stores information in continuous magnitudes even when the forward weights appear stationary. At a checkpoint, randomize within-cell distances while preserving every deployed value. Cross that intervention with keeping or resetting optimizer moments. Measure the timing and usefulness of subsequent sign flips on identical batches. If preserving distance ranks suffices, test a learner with only a few states of latent magnitude per sign against the full continuous reference.

### Can a model choose where a third level belongs?

Trained Ternary Quantization gives the positive and negative levels separate magnitudes. Compare a movable zero region with an asymmetric pair of nonzero levels under the same number of learned scale parameters. Derive the local condition under which increasing sparsity improves a downstream loss after scale refitting. Include a model with fixed support but learned magnitudes. An advantage conditional on support movement would distinguish connectivity learning from better amplitude resolution.

### Does native ternary training need more dimensions or more examples?

Spectra 1.1 expands the token range over which scaling can be measured. Cross width, depth and token count while holding the vocabulary, embedding policy and data mixture fixed. Fit separate predictive curves at equal parameter count and equal total encoded information, then reserve an entire size for extrapolation. If widening helps only when the embedding table grows too, the gain may belong to a dense component outside the proposed ternary scaling law.

### Can a binary student inherit general knowledge without inheriting teacher margins?

BitDistiller uses confidence-aware distributions, and BitNet Distillation targets downstream tasks. Decompose a teacher target into the winning class, its margin and the remaining conditional distribution. Transfer each component independently under identical token and update budgets. Compare unseen-task calibration and rare continuations alongside in-domain accuracy. A student that preserves the winning choice while collapsing alternative probabilities would expose information lost by a purely top-choice teaching policy.

### Which shared codewords receive conflicting gradients?

In AQLM, changing one vector affects every group using it. Measure the alignment of per-occurrence gradients before summing them, then split codewords with persistent disagreement and merge redundant ones to keep the table size fixed. Compare with frequency-based splits and random reassignment at the same number of changed indices. A conflict measure that predicts training progress but fails on fresh documents may be modeling a temporary minibatch imbalance.

### Can discrete index changes be made without disrupting the continuous optimizer?

PV-Tuning changes assignments while also fitting continuous parameters. A code swap alters which occurrences contribute to each codeword’s momentum. Derive a transport rule that moves the corresponding share of the optimizer state with the reassigned occurrences. Compare with untouched and reset states under identical forced swaps, then allow the learners to choose swaps. A benefit only in forced experiments would suggest that assignment selection already avoids damaging state transitions.

### Does vector structure help before or after the first gradient step?

LC-QAT restricts the vector table through an affine map, while QuIP# and AQLM provide different forms of sharing. Initialize flexible and constrained tables to exactly the same decoded weights. Match trainable degrees of freedom by freezing an equal-dimensional random subspace in the flexible table. Compare the span of achievable output corrections and held-out progress. If the constrained map wins only from its own initialization, the primary gain lies in construction.

### Should assignments and gains change on different time scales?

SQuAT separates vector direction from gain. Compare frequent gain updates with infrequent reassignment against the reverse schedule, keeping the total number of each operation fixed by redistributing them across training phases. Track whether gain drift makes old assignments stale or stabilizes them. Freeze gains temporarily near an assignment change as a causal test. The important outcome is lower loss after hard projection, since softer intermediate assignments can hide an unstable codebook.

### Can several sign planes learn complementary features?

BiLLM uses a second residual sign plane for selected weights. Train two planes jointly from the same post-training start and constrain either their decoded correlation or their output-gradient correlation. Compare against sequential residual fitting and a ternary student matched on total representational bits. Remove each plane in turn and measure whether the damaged tasks differ. If decorrelation improves the local approximation but both planes still serve identical outputs, the constraint has failed to induce functional specialization.
