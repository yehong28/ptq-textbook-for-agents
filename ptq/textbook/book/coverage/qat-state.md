# Training with quantized activations, attention and KV states

## Core

- [Q8BERT (2019)](https://arxiv.org/abs/1910.06188) — Quantization-aware fine-tuning simulates eight-bit weights and activations, estimates activation ranges from training statistics and propagates surrogate gradients. The activation range becomes part of the learned computation, with uncertain behavior on inputs unlike the training batches.

- [TernaryBERT (2020)](https://arxiv.org/abs/2009.12812) — The student combines ternary weights with eight-bit activations and learns from hidden representations, attention scores and predictions. This establishes several places to supervise recovery. Matching every internal coordinate may constrain solutions unnecessarily.

- [LLM-QAT (2023)](https://arxiv.org/abs/2305.17888) — Teacher-generated sequences and soft targets support decoder recovery with quantized weights, activations and per-token keys and values. This separates training with rounded states from rounding a learned checkpoint once. Simulating all positions in parallel leaves history-dependent cache rules unresolved.

## Methods

### What can recover while the original weights stay fixed?

- [OmniQuant (2023)](https://arxiv.org/abs/2308.13137) — This learned PTQ comparator optimizes clipping and equivalent transformations against block output error with activation rounding active in its joint configurations. It leaves the softmax output in higher precision and does not measure recovery of rounded probabilities.

- [SpinQuant (2024)](https://arxiv.org/abs/2405.16406) — Optimizing orthogonal transformations through quantized loss while freezing pretrained weights gives a restricted comparison for W4A4KV4 recovery. Its floating-point function is constrained, so any further benefit from changing weights can be tested separately.

- [SASQ (2025)](https://arxiv.org/abs/2512.14481) — Static Activation Scaling trains only activation quantization factors through simulated rounding. This isolates range adjustment from weight adaptation, leaving a question about rare states that fall outside a static training range.

### Joint adaptation with activation and cache rounding

- [ZeroQuant (2022)](https://arxiv.org/abs/2206.01861) — Layer-by-layer distillation fits a quantized block to its full-precision counterpart using a common upstream input. This enables local recovery without labels. A later quantized prefix may supply different states.

- [Squat (2024)](https://arxiv.org/abs/2402.10787) — Entropy-guided and distribution-aligned distillation specifically target attention distortion in small language models. Similar query and key distributions alone cannot guarantee agreement on which tokens a given query selects.

- [Low-Rank Quantization-Aware Training for LLMs (2024)](https://arxiv.org/abs/2406.06385) — LR-QAT places low-rank updates inside weight quantization. Its weight-activation experiments also quantize the cache while excluding the softmax output. A low-rank update may have limited ability to correct errors that vary sharply with context.

- [Rotate, Clip, and Partition (2025)](https://arxiv.org/abs/2502.15779) — Rotation and clipping initialize a W2A4KV4 student whose nonuniform weight partitions and model weights learn together. The learned intervals address weight distortion while activations and cached states remain subject to their own grids.

- [ReQAT (2026)](https://arxiv.org/abs/2606.15682) — For FP4 reasoning recovery, Q-FIT jointly calibrates scaling before rotary embedding and shifts after it. Repeated traces and selective entropy minimization then target confident symbolic choices. These stages need separate controls to identify the source of recovery.

### When matching the forward state changes the learning rule

- [Attn-QAT (2026)](https://arxiv.org/abs/2603.00040) — The simulated forward pass quantizes queries, keys, values and unnormalized probability tiles. Matching the rounded score reconstruction in backward and revisiting softmax gradient identities address instability that appears with an ordinary high-precision backward pass.

- [TRACE (2026)](https://arxiv.org/abs/2610.07767) — During reinforcement learning, captured rollout rounding decisions guide training-side fake quantization for MoE models. The reported low-bit rollout also quantizes the KV cache. Matching local rounding choices leaves the effect of longer student histories to be measured.

## Future work

### How many trainable degrees of freedom does a rounded state require?

SASQ changes activation scales, SpinQuant changes coordinates and LR-QAT permits weight edits. Fit all three under a common simulated graph, starting from the same rounded model. Estimate the subspace of output errors reachable with each parameterization and ask whether the unexplained component predicts gains from full fine-tuning. Compare matched trainable parameter counts and held-out sequences. If the linear prediction fails specifically at frequent code crossings, model the discrete jumps before adding further adaptation parameters.

### When is teacher attention a misleading training target?

TernaryBERT and Squat provide supervision inside attention. Several attention distributions can generate the same output when the corresponding values are nearly redundant. Define a teacher discrepancy that penalizes changes only in directions surviving multiplication by values and the output projection. Compare with full score matching and final-logit distillation on identical teacher examples. Deliberately duplicate some values to create known equivalent attention patterns. Penalizing their harmless redistribution should confer no advantage on this control.

### Which cache transition must the backward pass reproduce?

LLM-QAT can simulate independent per-token writes in parallel. A [KIVI](https://arxiv.org/abs/2402.02750)-style buffer changes how earlier tokens are represented as later tokens arrive. Build a differentiable replay that exposes each query to the corresponding historical representation. Compare an exact sequence of transitions with a static cache and randomized transitions at equal mean precision. Block gradients through older writes in one arm. This distinguishes benefits of seeing the right forward state from benefits of assigning credit to its creation.

### Can an old key receive credit from a rare future read?

LR-QAT and ReQAT supervise the consequences of quantized caches over finite sequences. A key that matters only at long distance may receive almost no useful gradient in short recovery batches. Sample distant reads conditionally on the stored position and derive an importance-weighted gradient estimator for the target context distribution. Compare with complete backpropagation on shorter sequences where it is affordable. Check variance under rare retrieval. A small average bias can conceal large errors on the oldest keys.

### Can a surrogate preserve both probability mass and useful gradients?

Attn-QAT shows that conventional backward identities can break when probability tiles are rounded. On small heads, enumerate randomized rounding outcomes and differentiate the exact expected output loss. Compare gradients from matched score replay, a mass-preserving surrogate and an ordinary straight-through estimator. Hold the forward quantizer identical. Test flat attention and sharply peaked rows separately. If low-bias gradients train poorly, distinguish their variance from a loss of curvature information by equalizing the gradient noise.

### When does revisiting a reasoning trace teach the wrong confidence?

ReQAT targets low-entropy symbolic decisions. A teacher can also be confidently wrong, especially on a subtly changed premise. Generate paired traces differing in one premise that reverses a downstream operation. Compare confidence reinforcement, verified-only reinforcement and ordinary distillation with identical trace counts and repeated exposures. Measure both token accuracy and the ability to revise a wrong intermediate conclusion. A gain on familiar digits that disappears when notation changes would suggest memorized transitions.

### What should happen when training and rollout round different values?

TRACE aligns rounding on recorded trajectories. Separate a disagreement caused by distinct scale estimation from one caused by the input state already having diverged. Replay the same activation tensors through both quantizers, then hold the quantizer fixed and switch activation histories. Use those two effects to decide which layers receive rollout guidance. Compare with random layers at the same supervision budget. Better local code agreement without improved generated answers would weaken the case for direct code imitation.

### Can a student learn a distribution of cache formats?

LLM-QAT and Rotate, Clip, and Partition train for specific precision configurations. Train a single student under a distribution of key and value formats, sharing weights while allowing a small set of format-specific scale parameters. Test an unseen precision pair and a change of group axis, alongside separately trained students of equal total token exposure. If transfer occurs only between formats preserving the same ordering of score errors, characterize that ordering before expanding the training mixture.

### Does local recovery move error into a later layer?

ZeroQuant matches block outputs and OmniQuant can modify how a block receives its inputs. A correction that reduces current output error may also enlarge downstream activation ranges. Fit a penalty on the next block's expected clipping distortion while retaining the current reconstruction objective. Compare with one additional block of direct supervision and a simple range penalty. Evaluate downstream losses after refitting all scales. If gains vanish after that refit, the intervention primarily corrected stale calibration.

### Can we separate recovery of the original model from learning a new task?

LLM-QAT uses generated sequences and ReQAT uses reasoning traces. Cross the presence of simulated state quantization with the presence of teacher supervision, including floating-point training controls followed by the same export. Measure loss on the recovery domain, untouched general text and tasks sensitive to long-lived cache entries. Remove simulated rounding at evaluation as an additional diagnostic. An improvement shared equally by the floating-point control should be attributed to added supervision before claiming a better quantization procedure.
