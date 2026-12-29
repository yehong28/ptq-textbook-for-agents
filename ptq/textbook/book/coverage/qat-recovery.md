# From block reconstruction to end-to-end QAT

## Core

- [BRECQ (2021)](https://arxiv.org/abs/2102.05426) — Optimizing a whole block allows layers to compensate for each other while retaining a local target. Its original experiments are in vision. The transferable idea is the boundary of the optimization problem.
- [OmniQuant (2023)](https://arxiv.org/abs/2308.13137) — Shows what can be learned from a small reconstruction set with the pretrained weights held fixed. Optimizing clipping and equivalent transformations through simulated quantization gives a concrete reference for deciding when full weight updates are necessary.
- [EfficientQAT (2024)](https://arxiv.org/abs/2407.11062) — Trains all parameters within blocks, then only step sizes end to end. A change of objective and a change of trainable variables can now be studied separately.

## Methods

### Which degrees of freedom should move?

- [ZeroQuant (2022)](https://arxiv.org/abs/2206.01861) — Layer-wise distillation supplies a local teacher target between pure reconstruction and a final language-model loss. It gives a way to study how much information must cross a block boundary.
- [SignRound (2023)](https://arxiv.org/abs/2309.05516) — Uses signed updates to optimize rounding. This is a restricted alternative to changing the underlying pretrained parameters and makes the role of the optimizer visible.
- [SpinQuant (2024)](https://arxiv.org/abs/2405.16406) — Uses gradients to choose a rotation within an equivalence class of high-precision networks. Its trainable variables change the quantized representation without requiring an ordinary task update to every weight.
- [TesseraQ (2024)](https://arxiv.org/abs/2410.19103) — Progressively resolves soft rounding choices inside block optimization. The useful comparison is how quickly decisions can become irreversible without destabilizing the fit.
- [LR-QAT (2024)](https://arxiv.org/abs/2406.06385) — Restricts weight changes to a grid-aware low-rank parameterization. This makes a whole-model training objective affordable while limiting which code changes can be reached.

### What must be simulated during training?

- [Understanding and Overcoming the Challenges of Efficient Transformer Quantization (2021)](https://arxiv.org/abs/2109.12948) — Connects structured activation outliers with particular attention patterns. The intervention can target the affected operation instead of training every layer at the same precision.
- [LLM-QAT (2023)](https://arxiv.org/abs/2305.17888) — Includes simulated quantization of weights, activations and cached states. These sources of error interact, so a run that changes them all needs individual and combined controls.
- [Attn-QAT (2026)](https://arxiv.org/abs/2603.00040) — Shows why recomputing a low-precision forward score in high precision during backward can change the gradient. The research problem is consistency of the derivative with the actual student.
- [QATFactory (2026)](https://arxiv.org/abs/2609.39223) — Compares which of the format’s numerical operations enter distillation or reinforcement learning. It provides a test of whether simulating every operation during training gives the best final model.

### How far should recovery run?

- [ParetoQ (2025)](https://arxiv.org/abs/2502.02631) — Reports substantially different representation movement in different bit regimes. A brief refinement schedule and a longer period of relearning may have different winners.
- [Scaling Law for Quantization-Aware Training (2025)](https://arxiv.org/abs/2505.14302) — Studies size, data and group size together and separates weight and activation contributions. Treat extrapolation to a different quantizer as an empirical question.
- [What Makes Low-Bit QAT Work for Reasoning LLMs? (2026)](https://arxiv.org/abs/2601.14888) — Examines PTQ initialization, objective and training-data choice for reasoning. A strong initialization can shift the amount of subsequent training needed to recover.

## Future work

### Which projections need a global loss after block fitting?

EfficientQAT gives step sizes an end-to-end update after local fitting. Compute the disagreement between local and global step gradients on a small sample. Spend a fixed trainable-parameter budget on projections with persistent disagreement. Compare with the largest reconstruction errors and a uniformly spaced subset. If disagreement varies across prompts, test whether it stabilizes at the level of a residual block.

### Is there a measurable point at which local reconstruction stops helping?

Save a sequence of partially reconstructed models. At each point, branch into continued block fitting and a short full-model refinement with identical training examples. Estimate the remaining local improvement and its transfer to token loss. A plateau in transfer before local error saturates would motivate a stopping rule based on marginal downstream value. Repeat after replacing mean squared error with a sensitivity-weighted objective.

### When do low-rank weight updates reach the same codes as full QAT?

A small continuous update can flip many nearly tied codes. Measure the singular spectrum of the continuous updates and separately of the decoded changes during full training. Initialize a low-rank run from the same point and test which high-value code flips it reproduces. If the required rank follows distance to rounding boundaries more closely than the spectrum, standard low-rank approximations may be choosing the wrong target.

### Can a curriculum avoid locking in early rounding errors?

TesseraQ progressively fixes decisions. Compare freezing groups in order of confidence, downstream sensitivity and stability under fresh data. Give all schedules the same number of free variables at each step. Temporarily release a random sample of old decisions and measure how much loss can still be recovered. High recovery in apparently confident groups would show that local certainty becomes obsolete as neighboring layers change.

### Is the two-to-three-bit transition a property of the grid or of the model?

ParetoQ observes different degrees of representation movement across precisions. Construct an intermediate rate with mixed two- and three-bit groups and another with a uniform alphabet of five or six levels. Match effective storage and training tokens. Compare internal similarities after accounting for rotations and rescalings that preserve the function. A transition that vanishes under alignment would weaken claims about relearning the representation itself.

### Can QAT recover from a cache that is already populated?

LLM-QAT simulates low-precision keys and values. Train on prefixes containing frozen pages written with earlier parameters and sample a range of page ages. Compare with fresh recomputation at equal backward tokens. Evaluate continuations that retrieve facts from old pages. Track the first layer whose attention changes. A gap concentrated on old entries would distinguish inconsistent history from a generally weak quantizer.

### Which backward computations actually need the rounded forward state?

Attn-QAT identifies a mismatch in attention recomputation. Test a broader hypothesis by selectively restoring stored low-precision intermediate values in backward, one operation at a time. Measure the change in the gradient direction and the next step’s discrete loss. If the gradient difference is large but the same codes change, exact replay may matter only near threshold crossings. Test this prediction on held-out blocks.

### Does preserving a high-precision teacher’s internal basis constrain the student?

SpinQuant can rotate a representation without changing its full-precision function. Train two students under the same final output loss. Add a hidden-state loss directly for one and after an optimal orthogonal alignment for the other. Include a third run without hidden matching. An improvement specific to aligned matching would show that the teacher provides useful intermediate information but its coordinates are unnecessarily restrictive.

### How does initialization change the apparent scaling law?

The scaling-law study varies model size, data and grouping. Repeat selected points with independent rounding, a strong calibrated PTQ start and a learned rotation. Separate the initial loss gap from the rate of recovery. Reserve entire model families when fitting the prediction. If initialization changes the slope as well as the offset, training budgets chosen from an ordinary rounding baseline will systematically misprice stronger starts.

### Does joint training across several bit widths preserve the lowest-precision solution?

Starting from ParetoQ’s width comparison, alternate width-specific updates and count how often a step that helps four bits harms two. Compare a shared grid, nested codes and a small width-specific correction at equal aggregate storage. The critical case is an improvement in the average teacher loss accompanied by damage to the lowest-precision student on rare inputs. Report the full response by width.
