# From block reconstruction to end-to-end QAT

## Core

- [BRECQ (2021)](https://arxiv.org/abs/2102.05426) — Optimizing a whole block allows layers to compensate for each other while retaining a local target. Its original experiments are in vision. The transferable idea is the boundary of the optimization problem. · [Repository walkthrough](../../repository-walkthroughs/core/2102.05426.md)

- [OmniQuant (2023)](https://arxiv.org/abs/2308.13137) — Shows what can be learned from a small reconstruction set with the pretrained weights held fixed. Optimizing clipping and equivalent transformations through simulated quantization gives a concrete reference for deciding when full weight updates are necessary. · [Repository walkthrough](../../repository-walkthroughs/026-OmniQuant.md)

- [EfficientQAT (2024)](https://arxiv.org/abs/2407.11062) — Trains all parameters within blocks, then only step sizes end to end. A change of objective and a change of trainable variables can now be studied separately. · [Repository walkthrough](../../repository-walkthroughs/core/2407.11062.md)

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

- [Bit-by-Bit (2026)](https://arxiv.org/abs/2604.07888) — Progressively lowers precision using nested grids and outlier-channel splitting. A useful ablation keeps the final grid fixed and varies only the order in which the network reaches it.

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#t2)

[ParetoQ](../../../output/main-conference.html#paper-Q433) · [ReQAT](../../../output/main-conference.html#paper-Q191) · [Training tokens and quantization gap](../../../output/main-conference.html#paper-Q160) · [WinQ](../../../output/main-conference.html#paper-Q195)

### Manuscript studies

#### II.2.1 · ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization

**NeurIPS 2025 · #433** · Zechun Liu, Changsheng Zhao, Hanxian Huang, Sijia Chen, Jing Zhang, Jiawei Zhao, Scott Roy, Lisa Jin, Yunyang Xiong, Yangyang Shi, Lin Xiao, Yuandong Tian, Bilge Soran, Raghuraman Krishnamoorthi, Tijmen Blankevoort, Vikas Chandra

[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/83b17fb3369b1effa97ca5409526b02e-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/83b17fb3369b1effa97ca5409526b02e-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/83b17fb3369b1effa97ca5409526b02e-Paper-Conference.pdf#page=1) · [pp. 4–6](https://proceedings.neurips.cc/paper_files/paper/2025/file/83b17fb3369b1effa97ca5409526b02e-Paper-Conference.pdf#page=4) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/83b17fb3369b1effa97ca5409526b02e-Paper-Conference.pdf#page=8)

ParetoQ trains language models with rounded weights at precisions ranging from binary to four bits. The authors vary both the training schedule and the function that maps a weight onto the available levels. In the ternary representation each weight takes one of three values. The paper expresses that as about 1.58 bits, the base-two logarithm of three.

The authors separate initialization from learning the quantizer. They compare starting from pretrained weights with learning under the low-bit constraint from the beginning. For the rounding rule they test ranges derived from observed weight statistics and ranges adjusted by training. They evaluate the position of the discrete levels as well as the scale. The reported choice of quantization function varies with the number of available values.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/83b17fb3369b1effa97ca5409526b02e-Paper-Conference.pdf#page=1) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/83b17fb3369b1effa97ca5409526b02e-Paper-Conference.pdf#page=8)

On Llama 3 8B the authors compare that representation with two-bit weights, which have four possible values. They report language-model perplexity and average task accuracy for the same model size.

Table 1 gives the grouping convention and average bits per weight for each competitor. The two ParetoQ rows below both use channel-level scales. The accuracy average combines five task columns, while the final column reports perplexity. Other rows use fixed groups of 128 weights, with bit counts that include additional storage.

##### Reported results  ·  [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/83b17fb3369b1effa97ca5409526b02e-Paper-Conference.pdf#page=8)

For Llama 3 8B, ParetoQ reports perplexity of 8.0 and average accuracy of 71.2 at two bits. At 1.58 bits the corresponding numbers are 8.6 and 69.0.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/83b17fb3369b1effa97ca5409526b02e-Paper-Conference.pdf#page=1)

> “a notable learning transition between 2 and 3 bits … for learning 2-bit networks or below, the representations change drastically.”

##### Our interpretation of the idea

We would choose the two-bit row on this checkpoint if both versions fit and predictive quality drove the decision. A hard memory limit could instead permit a larger ternary model. That is a different comparison involving packing, supported arithmetic and model size. We would verify bytes and throughput before drawing conclusions from the nominal 1.58-bit rate.

#### II.2.2 · ReQAT: Achieving Full-Precision Reasoning Accuracy with 4-bit Floating-Point Quantization-Aware Training

**ICML 2026 · #191** · Janghwan Lee, Sihwa Lee, Jinseok Kim, Yongjik Kim, Jieun Lim, Jinwook Oh, Jungwook Choi

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26an/lee26an.pdf) · [Proceedings](https://proceedings.mlr.press/v306/lee26an.html) · [OpenReview](https://openreview.net/forum?id=aKY52fnzgc)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26an/lee26an.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26an/lee26an.pdf#page=4) · [pp. 17–18](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26an/lee26an.pdf#page=17)

ReQAT focuses on positions where a reasoning model originally put most of its probability on one token, often a digit or an operator. The method revisits the same reasoning traces under four-bit arithmetic and penalizes uncertainty at selected positions. It also calibrates the starting representation before quantization-aware training.

Calibration first pairs channels that mix under rotary position encoding. It initializes their scales from key magnitudes and searches for reciprocal changes to queries and keys, along with a shift of keys after the rotary transformation. During training the token loss receives an additional weighted entropy term. The weight diminishes for positions where the reference prediction was already uncertain.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26an/lee26an.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26an/lee26an.pdf#page=4) · [pp. 17–18](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26an/lee26an.pdf#page=17)

The authors test whether more conventional training can also recover accuracy. They vary the number of full-precision epochs before post-training conversion and, separately, run one to five ordinary quantization-aware epochs starting from a common four-epoch checkpoint.

The two rows of Table 9 use different references. For conversion after fine-tuning, each epoch count has its own corresponding full-precision model. The quantization-aware sweep starts from the same full-precision checkpoint throughout. The entries express the difference in AIME-120 accuracy in percentage points for each of the five training durations.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26an/lee26an.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26an/lee26an.pdf#page=4) · [pp. 17–18](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26an/lee26an.pdf#page=17)

R1-Llama-8B NVFP4 W4A4KV4 still trailed the full-precision fine-tune on AIME-120 after extending ordinary QAT from one to five epochs from the same four-epoch checkpoint. The deficit moved from 13.02 points to 11.88 at epoch four and 13.65 at epoch five. Extending fine-tuning before PTQ also failed to close the gap (Table 9).

##### From the paper  ·  [p. 17](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26an/lee26an.pdf#page=17)

> “increasing FT epochs before PTQ does not close the NVFP4 W4A4KV4 gap and can even widen it”

##### Our interpretation of the idea

Training longer spreads updates across the entire trace. If a small number of initially confident choices determine the final answer, an improvement in average token prediction could leave those particular choices unreliable. The deficit is measured against the corresponding full-precision baseline, so changes in the gap alone do not say whether the quantized model’s absolute accuracy rose or fell.

#### II.2.3 · Scaling Law for Quantization-Aware Training

**ICML 2026 · #160** · Mengzhao Chen, Chaoyi Zhang, Jing Liu, Yutao Zeng, Zeyue Xue, Zhiheng Liu, Yunshui Li, Jin Ma, Jie Huang, Zhou Xun, Ping Luo

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26gl/chen26gl.pdf) · [Proceedings](https://proceedings.mlr.press/v306/chen26gl.html) · [OpenReview](https://openreview.net/forum?id=fXr3uPr1G5)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26gl/chen26gl.pdf#page=1) · [pp. 3–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26gl/chen26gl.pdf#page=3)

Quantization-aware training rounds selected tensors during the forward pass so the model can adapt to the arithmetic used at deployment. The authors fit a scaling law for the loss gap that remains after this adaptation. For four-bit training they distinguish errors associated with stored parameters from those introduced as each batch produces new activations.

The decomposition treats the extra loss with both operands quantized as a sum of two measured increments. Each increment subtracts the BF16 loss from a separately trained run at the corresponding precision. The authors compare this sum with the measured joint loss gap across configurations. They report a correlation coefficient of 0.906 for the two quantities.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26gl/chen26gl.pdf#page=1) · [pp. 3–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26gl/chen26gl.pdf#page=3)

The authors measure the difference in loss between quantization-aware training and BF16 runs while varying model size, training tokens and the number of values sharing a scale. After quantizing weights and activations together, they repeat the sweeps with one operand held at 16 bits and fit the two sets of loss differences separately.

The model-size sweep spans 74M, 145M, 298M and 594M parameters at 100B tokens. The token sweep fixes the 594M model and varies the amount of data through 10B, 20B, 50B and 100B tokens. Curves distinguish groups of 32 through 256 from scales shared across a token or channel.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26gl/chen26gl.pdf#page=1) · [pp. 3–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26gl/chen26gl.pdf#page=3)

Figure 2b shows different W4A4 loss gaps at the same parameter count. In Figure 6, increasing training data from 10B to 100B tokens raised the average gap to BF16 by 43% for W4A16 and 12% for W16A4.

##### From the paper  ·  [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26gl/chen26gl.pdf#page=6)

> “weight quantization error increases more sharply with more training tokens than activation quantization error.”

##### Our interpretation of the idea

Extra training could allow the network to adapt to rounding. It could also let the BF16 model exploit small refinements that a coarse weight grid cannot retain. Both runs might improve in absolute terms even as the difference increases. The stronger token dependence for weights gives a reason to check relative progress over the entire planned training budget.

#### II.2.4 · WinQ: Accelerating Quantization-Aware Training of Language Models Around Saddle Points

**ICML 2026 · #195** · Dongyue Li, Zechun Liu, Kai Yi, Zhenshuo Zhang, Changsheng Zhao, Raghuraman Krishnamoorthi, Harshit Khaitan, Hongyang R. Zhang, Steven Li

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26dr/li26dr.pdf) · [Proceedings](https://proceedings.mlr.press/v306/li26dr.html) · [OpenReview](https://openreview.net/forum?id=lIQnUtwWVb)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26dr/li26dr.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26dr/li26dr.pdf#page=5) · [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26dr/li26dr.pdf#page=8) · [p. 20](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26dr/li26dr.pdf#page=20)

During quantization-aware training, the optimizer can move an underlying weight several times before its rounded value changes. WinQ studies the curvature of the loss near these regions. It periodically moves the underlying weight partway toward its rounded value and evaluates gradients after adding noise to the weights. The paper also applies this procedure to several precisions sharing one set of parameters.

At every iteration WinQ samples independent Gaussian perturbations and quantizes the perturbed weights for the gradient calculation. The optimizer applies that gradient to the original latent weights. After every K updates it forms a weighted average of the new latent tensor and its quantized version. The interpolation coefficient controls how much of the distance to the current quantization level remains.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26dr/li26dr.pdf#page=1) · [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26dr/li26dr.pdf#page=8) · [p. 20](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26dr/li26dr.pdf#page=20)

In a preliminary multi-precision experiment on Llama 3 1B, the authors train a single model for one-, two-, three- and four-bit weights while retaining 16-bit activations. They compare Matryoshka training at equal steps and report separate single-width runs.

Table 11 uses separate sections for training a checkpoint at one width and training a shared checkpoint. The zero-shot average combines ARC-Easy, ARC-Challenge, BoolQ, PIQA, Social IQa, HellaSwag, OpenBookQA and WinoGrande. The one-bit ParetoQ run also supplies a WikiText-2 perplexity reference of 16.9.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26dr/li26dr.pdf#page=1) · [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26dr/li26dr.pdf#page=8) · [p. 20](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26dr/li26dr.pdf#page=20)

At 240K training steps on Llama 3 1B with 16-bit activations, the one-bit versions of Matryoshka and WinQ gave WikiText-2 perplexity of 44.0 and 20.7 and eight-task accuracy of 46.5 and 47.4 respectively. Single-width ParetoQ reached 51.9 accuracy at 640K steps (Table 11).

##### From the paper  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/li26dr/li26dr.pdf#page=1)

> “We find that the weights converge to flat regions around saddle points”

##### Our interpretation of the idea

The one-bit representation shares its parameters with versions that have more levels available. An update that improves typical word probabilities across widths might barely change which answer the smallest model selects. The gap to a dedicated one-bit run could reflect interference between widths, but its larger training budget also gives it more opportunities to adapt.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### Stopping weights from changing bins can suppress useful learning

Repeated flips across rounding boundaries look wasteful. In [Overcoming Oscillations, ICML 2022, Table 4](https://proceedings.mlr.press/v162/nagel22a/nagel22a.pdf#page=7), a fixed penalty reduces oscillating weights in three-bit MobileNetV2 from 4.93% to 0.01%. ImageNet accuracy appears to rise from 64.97% to 68.04%. After both networks refresh batch-normalization statistics, the comparison reverses to 69.50% versus 68.57%. Ramping up the penalty leaves 1.11% oscillating yet reaches 70.26%.

**Test.** Recompute statistics for every arm and compare early and late changes separately. The experiment used three seeds and eight-bit boundary layers. The batch-normalization mechanism is specific to this architecture.

### Keeping the last block precise backfired at a billion parameters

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

Starting from the nested grids of Bit-by-Bit, alternate width-specific updates and count how often a step that helps four bits harms two. Compare a shared grid, nested codes and a small width-specific correction at equal aggregate storage. The critical case is an improvement in the average teacher loss accompanied by damage to the lowest-precision student on rare inputs. Report the full response by width.
