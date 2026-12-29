# Updating quantized parameters directly

## Core

- [BinaryConnect (2015)](https://arxiv.org/abs/1511.00363) — The original continuous parameter accumulates updates while a discrete copy participates in propagation. This establishes exactly what must be replaced if the continuous copy is removed. · [Repository walkthrough](../../repository-walkthroughs/core/1511.00363.md)

- [QFT (2023)](https://arxiv.org/abs/2310.07147) — Targets full-parameter fine-tuning with low-precision weights, gradients and optimizer states. The question changes from which parameters to freeze to which information about their updates must survive rounding. · [Related code comparison](../../repository-walkthroughs/core/2310.07147.md)

- [Direct Quantized Training with Stochastic Rounding (2024)](https://arxiv.org/abs/2412.04787) — Makes a direct update to stored low-precision weights possible even when most steps are smaller than the local spacing. Rounding noise and the expected movement of the code become separate design choices. · [Repository walkthrough](../../repository-walkthroughs/core/2412.04787.md)

## Methods

### Where does a sub-step update go?

- [Eight-bit optimizers (2021)](https://arxiv.org/abs/2110.02861) — Quantizes optimizer histories blockwise. It gives a control that leaves parameter storage unchanged, isolating the effect of losing detail in the state that determines the next update.

- [Collage (2024)](https://arxiv.org/abs/2405.03637) — Uses multiple low-precision components to account for numerical errors. Its lost-information measurement provides a diagnostic for comparing the effects of retaining different kinds of residual.

- [ECO (2026)](https://arxiv.org/abs/2601.22101) — Feeds weight-rounding error back into momentum. The missing part of an update can influence future steps without a separate full-precision weight tensor.

- [DUET (2026)](https://arxiv.org/abs/2612.18371) — Uses a budget of discrete transitions and allocates them to selected binary or ternary weights. This competes with rounding each coordinate independently.

- [Structured Subspace Stochastic Rounding (2026)](https://arxiv.org/abs/2610.36587) — Studies the correlation structure of gradient rounding. It highlights why checking unbiasedness per coordinate alone can miss systematic distortions in the gradient sent to earlier layers.

### Which coordinates can change?

- [GaLore (2024)](https://arxiv.org/abs/2403.03507) — Projects gradients into a low-rank space while permitting changes to the full parameter matrix. It supplies the unquantized projection control for experiments on discretized updates.

- [Q-GaLore (2024)](https://arxiv.org/abs/2407.08296) — Quantizes the gradient projection and adapts refresh decisions across layers. This separates errors from an outdated subspace and errors from representing the current one poorly.

- [SALTQ (2026)](https://arxiv.org/abs/2612.24385) — Concentrates independent low-bit weight updates on salient columns while learning shared offsets elsewhere. It gives a task-aware alternative to projecting every update into a low-rank subspace.

### Obtain an update without backpropagating through the grid

- [QuZO (2025)](https://arxiv.org/abs/2502.12346) — Estimates directions through low-precision forward evaluations and uses stochastic rounding to reduce bias. It avoids treating the rounding operation as locally differentiable.

- [Quantized Evolution Strategies (2026)](https://arxiv.org/abs/2602.03120) — Perturbs a quantized model directly and optimizes from the measured objective. The usefulness of a perturbation depends on how it changes codes, which can differ sharply from its nominal continuous size.

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#t9)

[PV-Tuning](../../../output/main-conference.html#paper-Q467)

### Manuscript studies

#### II.9.1 · PV-Tuning: Beyond Straight-Through Estimation for Extreme LLM Compression

**NeurIPS 2024 · #467** · Vladimir Malinovskii, Denis Mazur, Ivan Ilin, Denis Kuznedelev, Konstantin Burlachenko, Kai Yi, Dan Alistarh, Peter Richtarik

[Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/091166620a04a289c555f411d8899049-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=1) · [pp. 4–6](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=4) · [pp. 8–10](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=8)

PV-Tuning separates two choices in a compressed model. It can adjust the continuous values that represent the weights, and it can change the assignment of individual weights to those values. The method alternates between the two updates. The authors test an unrestricted assignment update and one limited to a subset of the parameters.

A partition groups weights that share the same quantized value. Holding the partition fixed, the optimizer can move a representative value, changing every weight in its group together. For the other step, the authors use a local approximation to the loss to choose changes of group membership. Restricting that step limits how many weights can move to different groups in a single update.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=1) · [p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=6) · [pp. 8–10](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=8)

They also add a straight-through estimator, which passes a gradient through a discrete operation as though it were smooth. The Llama 2 7B comparison includes models initially compressed using vector quantization or GPTQ.

The authors start from several separately quantized checkpoints. Within each starting configuration the table puts the variants of the update side by side and records language modeling perplexity as well as mean zero-shot accuracy. Comparisons down a single block keep the original weight representation fixed. Moving from the vector-quantized block to the GPTQ block changes both the representation and its bit budget.

##### Reported results  ·  [pp. 8–10](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=8)

On Llama 2 7B with 1.58-bit vector quantization, continuous tuning alone scores 52.14 zero-shot, unrestricted linearized PV scores 52.08, restricted PV scores 53.36 and restricted PV plus the straight-through estimator scores 55.22. With 2.14-bit GPTQ, adding the estimator to restricted PV changes 52.17 to 51.90.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=1)

> “we question the use of STE for extreme LLM compression, showing that it can be sub-optimal”

##### Our interpretation of the idea

The result we would carry forward depends on which comparison we make. The unrestricted variant barely changes the score relative to continuous tuning alone. Restricting the update helps, and putting the straight-through estimator back helps again in the vector case. Its sign reverses for GPTQ. The formats use different rates, so this evidence cannot isolate the format alone as the cause.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### Unbiased rounding keeps a run alive while scaling gets worse

Remove the high-precision master weights and round each FP8 update stochastically. In [ECO, ICML 2026, Tables 1–2](https://proceedings.mlr.press/v306/nikdan26a.html), nearest rounding diverges at all six tested sizes. Stochastic rounding finishes, yet C4 validation loss rises from 2.8378 at 430M to 2.9471 at 800M with more training tokens. Feeding rounding error into momentum alongside stochastic rounding restores the downward trend, 2.6544 to 2.5399. In a separate INT4 DeepSeek-MoE fine-tune, both ordinary rounding schemes diverge without masters.

**Control.** Match random seeds and trace accumulated update error over time. A single unbiased rounding operation does not guarantee a useful training trajectory.

### Giving the second moment finer scales can destabilize Adam

On GPT-2 Medium for E2E-NLG, [Memory Efficient Optimizers with 4-bit States, NeurIPS 2023, Table 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/3122aaa22b2fe83f9cead1a696f65ceb-Paper-Conference.pdf#page=6) holds the first-moment quantizer fixed and changes how the second is encoded. With a dynamic-exponent grid that admits zero and no stable embedding, shrinking blocks from 2,048 to 128 raises the unstable fraction from one of three runs to two of three. At 128, stochastic rounding leaves one failure. Removing zero yields three stable runs and 67.4 BLEU, against 67.7 for 32-bit AdamW.

**Diagnostic.** Inspect the smallest denominators in the update, since tiny second moments can amplify noise. Three runs motivate this check but give a weak estimate of failure probability.

### Sending smaller groups cannot compensate for sending the wrong quantity

In sharded training, why transmit full-precision parameters if four bits suffice for inference? [SDP4Bit, NeurIPS 2024, Tables 1 and 3](https://proceedings.neurips.cc/paper_files/paper/2024/file/10826a1a80f816ea98d559d7c7a97973-Paper-Conference.pdf#page=8) reports final Pile validation loss of 2.29392 without compression for GPT-125M. Sending four-bit weights in groups of 2,048 raises it to 2.57312. Groups of 32 recover only part of the gap at 2.39580. Sending quantized weight differences at group size 2,048 reaches 2.29274. The ordering also holds at 1.3B.

**Test.** Account for the reference copy needed to reconstruct each update. This comparison concerns communication during training. It gives no estimate of the quality of a standalone four-bit checkpoint.

## Future work

### What part of the missing update deserves a memory?

ECO stores information about rounding in momentum. Compare retaining the signed error, its projection on the current gradient and a small set of persistent directions. Match total stored bits and compare both cumulative parameter drift and final task loss. A compressed residual that predicts future movement but fails to reconstruct the historical weight trajectory would imply that exact historical reconstruction is an unnecessarily strong objective.

### Can momentum distinguish an old error from a new gradient?

In an error-feedback optimizer a sudden change of task can bring a correction from the previous task into the first updates on the new one. Alternate two tasks with controlled gradient alignment. Reset the optimizer, preserve all state, or remove only the estimated rounding component. A difference concentrated on conflicting task pairs would motivate different decay times for gradients and accumulated quantization error.

### How should a discrete transition budget be divided across layers?

DUET chooses how many discrete changes to make. Test whether dividing that budget by proposed update magnitude, predicted loss improvement or the number of stalled coordinates gives better generalization. Compare at a fixed total number of transitions and again at fixed decoded movement. A large jump in one coarse group can cost more loss than many small jumps elsewhere, making either count alone a misleading control.

### Can correlated rounding preserve a useful projection exactly?

Construct a joint distribution over neighboring code choices whose coordinate means match a desired update while the sum along a sensitive activation direction varies as little as possible. Solve small groups exactly to find the attainable variance. Compare with independent rounding and a common random draw. If preserving one direction increases variance in equally important neighboring directions, extend the objective to a calibrated subspace.

### When should a projected optimizer refresh its basis?

Q-GaLore changes its projection at layer-dependent intervals. Estimate how much of the next proposed update is discarded by the current basis and how much would be lost by quantizing a fresh one. Test whether their difference predicts the value of a refresh. Freeze the underlying gradient stream first. Then allow trajectories to diverge and check whether changing the basis also invalidates old momentum coordinates.

### Does saliency predict the sign of a useful code move?

SALTQ identifies columns with large potential influence. Within each selected column, compare ranking proposed code changes by gradient magnitude, signed finite difference and consistency of the direction across independent minibatches. Equalize changed codes. A consistent small gradient may predict a more useful irreversible move than a large noisy gradient. Test the claim on rare labels where minibatch agreement is intrinsically low.

### What is the right perturbation size for a quantized objective?

In QuZO, a perturbation can vanish at one precision and change thousands of codes at another. Choose the perturbation magnitude to produce a target fraction of changed codes, then compare with a fixed continuous norm. Estimate the bias and variance of both rules against exact neighbors on small groups. The useful operating point may depend more on the number of examples in a loss estimate than on the bit width.

### Can the same random examples improve both sides of a discrete comparison?

Evolution strategies often compare noisy evaluations. Pair each proposed quantized edit with an opposite edit on exactly the same prompts and sampled random variates. Measure the gain in precision when the two decoders quickly diverge. If shared randomness helps only before the first changed token, hybrid objectives could use paired prefix losses and independent continuation samples after the divergence.

### Which rare features disappear first when the optimizer state is compressed?

Blockwise encoding of a second moment can make a rare feature share its range with common features. Construct a task with controlled gaps between appearances of a rare label. Vary the block assignment without changing data order. Measure overshoot on the first update after a gap. If a stable grouping by activity frequency reduces damage, optimizer state might need a grouping rule distinct from the weights.

### What evidence would justify abandoning a master copy?

Compare direct updates, error feedback and a high-precision reference from identical checkpoints. Match the useful training data, then separately match the amount of persistent state by allowing the smaller methods additional correction variables. Include a late learning-rate decay and a domain change. A method that matches the reference during rapid learning may fail precisely when the final adjustment is much smaller than a code step.
