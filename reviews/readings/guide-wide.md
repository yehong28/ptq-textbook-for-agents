# What other fields teach us about quantization research

[Six chapters](../../core/research.md) · [Companion guide to 181 papers](guide.md) · [Reading log](coverage.md) · [Source gaps](gaps.md)

The other **164 rejected submissions** in the 2027 catalog range from image compression to learning dynamics. Some are neighbors of the textbook’s main topic. We kept them because a way of testing an idea can travel much farther than the idea itself. The records cover 3,948 extracted pages, 510 official review documents and 1,527 other archived notes. Five submissions cite missing sections or separate supplements, concerning [Gaussian representations](batch-010/CJf168TUPG.md), [embodied models](batch-010/DzzRKx58pI.md), [expert replacement](batch-011/RTYrjX19YU.md), [rounding error cancellation](batch-012/TI7DwVcwBN.md) and [stored embeddings](batch-012/WyV00BlzED.md). One [PaceVLA](batch-012/aL4SasjCZg.md) review concerns another paper. It contributes to the count of documents read and supplies no evidence about PaceVLA.

Each paper has one entry below. The questions are our editorial takeaways. The links lead to the paper-specific evidence, including whether a test was run, proposed in discussion or suggested here. The numbers identify entries in the [full queue](ledger.tsv). The sections serve as routes through the material. Their lengths do not measure reviewer consensus or establish that the papers are equally novel.

## Three disagreements worth following

**Did the proxy fail, or was the experiment set up to miss its effect?** In [feature correlation preservation](batch-008/4P0gseVIi1.md), improving both correlation and reconstruction error tells us little about the extra information in either. Two intermediate variants actually disagree on which representation is better. A frozen-backbone transfer test can adjudicate. In [GraphPTQ](batch-015/yPW4aTeUq4.md), a single output-head decision almost completely explains a large gap attributed to other choices. Find two alternatives that disagree on the variable of interest, then remove the one switch that could settle the contest for an unrelated reason.

**Is there anything left to predict?** [Pedestal shifting](batch-012/ZCJ8N4y9BC.md) applies a gate that already makes a learned direction close to the mean. [Static choices in training](batch-010/FMo2cupFU2.md) can mimic a selector. [LoadMatch](batch-015/tyokGv9qrV.md) can match a small search in throughput and still save setup work. If a cheap rule picks the same point, measure what the new method saved in reaching it. If the rules rarely disagree, study the costs of the few disputed choices.

**Was the reviewer right for the reason they gave?** In [Pinning Visual Paths](batch-008/55ESL48ES7.md), reviewers identified a puzzle about retrieval and classification that turned out to be a copied column from another dataset. In [SyRA-DiT](batch-015/xoueBlu031.md), restoring omitted work reversed a speed claim. In [looped models](batch-015/zaBYeZd24c.md), a stronger simple method beat an adaptive controller while a timing experiment still revealed an interesting change across architectures. Before discarding a project, write down which claim failed and what experiment still teaches something.

## Browse by question

- [What is the new idea?](#1-what-is-the-new-idea) · 18 papers
- [Which intuition should I test?](#2-which-intuition-should-i-test) · 26 papers
- [What is the cheapest decisive control?](#3-what-is-the-cheapest-decisive-control) · 45 papers
- [What decision is still hard to make?](#4-what-decision-is-still-hard-to-make) · 25 papers
- [What is the contribution worth?](#5-what-is-the-contribution-worth) · 32 papers
- [Which assumption might be wrong?](#6-which-assumption-might-be-wrong) · 18 papers

## 1. What is the new idea?

[Read chapter 1](../taste.md)

| Queue | Transferable question or lesson | Paper and discussion |
|---:|---|---|
| 28 | A useful diagnosis of a kernel can survive when the proposed repair is dominated. Compare against leaving keys untouched. | [What Does Key Quantization Actually Change in a Delta Rule? The Step Size.](b/HOyAPHHe3q.md) |
| 71 | Showing that scores disagree is a start. Name a real selection procedure that would change its choice. | [Text Scores Do Not Establish Performance on Lexically Non-Diagnostic Speech Tasks: A Qwen2-Audio Quantization Case Study](d/v5Z8GhEgnv.md) |
| 225 | Is scheduling the contribution? Hold it fixed and remove just the correction term from the selector. | [MosaicQuant: Inlier–Outlier Disaggregation for Unified 4-Bit LLM Quantization](batch-008/1HBkg8Exll.md) |
| 227 | What valuable capability does the competing intervention sacrifice? A stress curve can remain informative without settling deployment. | [Beyond Suppression: Measuring Concept Erasure Durability in Diffusion Models](batch-008/1ivz5AasHb.md) |
| 239 | Predicting the net change in accuracy, the total number of flips and the identities of flipped items are distinct claims. | [Compression-Induced Representational Dissonance: Anticipating and Suppressing Prediction Flips](batch-009/78hwS03RCf.md) |
| 251 | Test whether a bound improves model selection separately from whether it is tighter on one fixed model. | [Behavioral Capacity Certificates for Quantized Language Models](batch-009/BLtMieC3Ds.md) |
| 257 | Which decision did the diagnostic change? Substitute a simple rule without shortening recovery training. | [Rank Trajectories for Adversarial Robustness via Quantized Tensor Train](batch-010/DH1IOY829U.md) |
| 266 | Separate causing a failure, rescuing it and predicting which unseen cases can be rescued. | [When Weight Fidelity Misleads: Concept-Erasure Safety Edits Under Diffusion-Model Quantization](batch-010/GDTAORcpJ3.md) |
| 278 | Does the adaptation objective work equally well at full precision? Test the interaction on a common held-out split. | [Privacy-Aware Post-Training Quantization for Mitigating Membership Inference in Diffusion Models](batch-011/N3DesjnN82.md) |
| 305 | A failed self-report leaves the elicitation protocol in doubt. Compare against an observer with access to the same public signals. | [Anosognosia in LLMs: Probing Self-Awareness of Quantized Computational Substrate](batch-012/X4XngsoBml.md) |
| 317 | Differentiate locating an injected fault from ranking intact models. Conceal the fault and score prospective repair choices. | [The Blind Spot of Post-Training Quantization in Mixture-of-Experts Models](batch-013/bNf0dn2qro.md) |
| 324 | Is the gain a better optimizer or cheaper communication? Cross precision and basis before compressing messages. | [Hadamizer: Spatio-Temporally Adaptive Hadamard Rotation for Low-Precision Distributed Optimization](batch-013/ccVPJNt8JD.md) |
| 336 | A supportive chair and unexplained rejection leave the decisive objection unidentified. Retain both in the record. | [Rethinking Quantized LLM Fine-Tuning: An Adaptive-Grouping Alternating Zeroth-Order Algorithm in Continuous Mapping Space](batch-014/kaA2itb1S8.md) |
| 345 | Separate a useful boundary rule from the ability to predict a better allocation when the rule fails. | [LayerShield-QAT: Accuracy-Preserving Integer Quantization for Physics-Grounded Edge Regression](batch-014/nzAHo1Cp7l.md) |
| 346 | If a revision changes the claimed benefit, reconsider which competitors address the new question. | [ThunderWorld: Efficient World Model Generation with Selective FP4 Refinement via Native GEMMs](batch-014/oGWaGHIPWm.md) |
| 353 | Calibrate each selected policy independently. At equal coverage, how much interval width does the sophisticated planner save? | [Temporal Quantization for Diffusion Models with Certified Error Bounds](batch-014/qdmyQhwFss.md) |
| 370 | Separate the accuracy gained by an adapter from the option to store either version through inversion. | [WTN: Low-Rank Invertible Adapters for Low-Bit Embedding Cache Migration](batch-015/yBCwV2vj8o.md) |
| 376 | Draw the training and deployment paths separately. A decoder can shape an encoder during training and disappear at inference. | [LatentQuant: Preserving the Policy-Facing Latent Contract under NVFP4 VAE Quantization](batch-016/zbC2iH2uy9.md) |

## 2. Which intuition should I test?

[Read chapter 2](../intuition.md)

| Queue | Transferable question or lesson | Paper and discussion |
|---:|---|---|
| 11 | Bin examples by reference answer length. The damaged model’s own verbosity can redefine which cases count as hard. | [ReplaySSM: Cache SSM Inputs, Not State](a/8bCJW8E9CL.md) |
| 232 | A successful method might remove the cost of a constraint. Compare two methods as the constraint tightens. | [Feature Correlation Preserving Quantization for Analog Compute-in-Memory](batch-008/4P0gseVIi1.md) |
| 237 | Calibrate again on the trajectories made by the correction. A small average residual can hide dependence on earlier noise. | [FROM PREDICTABLE DISCREPANCY TO RESIDUAL VARIANCE: CORRECTING QUANTIZED DDIM SAMPLING](batch-009/6EUV1IdU9C.md) |
| 241 | Look for a gain where two modalities disagree on local ordering. Try an equally cheap learned difference. | [Relation Matters: Learning Local Relations for Binary Infrared-Visible Image Fusion](batch-009/7Y0QIJSohA.md) |
| 242 | Two models can respond identically to a transformation from different starting predictions. Check both levels and changes. | [ResponseScope: Measuring Finite-Response Distortion in Compressed Models](batch-009/7hyFiIpcLn.md) |
| 247 | Map consecutive rounded states back to the model and measure whether the change helps held-out denoising. | [PolyLoRA: Discrete-Continuous Transversal Updates for Quantized Diffusion Adaptation](batch-009/9xxrtedMRD.md) |
| 253 | Predict the sign of a compression interaction on unseen families. Compare against knowledge of the operators alone. | [Compression Hypercube: A Unified Framework for Pruning, Quantization, and Distillation](batch-009/BQVwlEEFWr.md) |
| 255 | Does a sensitivity measure predict more than perturbation size? Repeat with equal norms, keeping error directions intact. | [Repurposing Influence Diagnostics for Low-Bit 3D Object Detection Models](batch-009/Bp5sMtU8BH.md) |
| 264 | Check what target each competitor reconstructs after an upstream change. Even identical data and budgets leave room for a mismatch. | [Layerwise Error Attribution for Fast and Robust Mixed-Precision Post-Training Quantization](batch-010/Fiuq2wls5v.md) |
| 272 | Cross generation source with preserved or clipped endings. Record truncation separately from learning at each token budget. | [Quantization Can Preserve Verification While Degrading Self-Generated Supervision](batch-010/J09wbKGDLf.md) |
| 273 | Compare first divergence with eventual task loss. Fix generated tokens and restore state buffers separately. | [Beyond Average Success: Outcome Reversals and Delayed Divergence in Quantized Vision-and-Language Navigation](batch-010/JwPObstJCQ.md) |
| 281 | What fraction of two-sided probes actually cross a quantization boundary? Measure improvement per pair of model calls. | [Query Complexity of Forward-Only Hebbian Learning: Theory and a Native Fit for Diffusion Models](batch-011/NR8lYUNnka.md) |
| 285 | Hold the mean error fixed and vary its direction relative to the next layer’s sensitive subspace. | [ModTrain: Training Modulated Diffusion Models for Extreme Low-Bit Quantization](batch-011/PXGDPZB3Av.md) |
| 287 | Compare independent frame mistakes with an identity error that repeats across a track. More observations can reinforce the error. | [MonoVoc: Efficient Object-Centric Open-Vocabulary 3D Gaussian Mapping from Monocular Video](batch-011/PpiIDkt17I.md) |
| 300 | A solver can match endpoint distributions and still pair the wrong individuals. Compare the joint distribution on tractable examples. | [QDSB: Quantized Diffusion Schrödinger Bridges](batch-012/WS1ZR4uzit.md) |
| 301 | Separate how many tokens are exposed, how noisy each becomes and how much a fixed error matters at each denoising stage. | [Not All Tokens Are Equal: Rethinking Quantization for Diffusion Language Models](batch-012/WV17ZUKkZX.md) |
| 312 | A direction can retain discrimination while decisions change. Validate the decision threshold separately on new prompt families. | [The Signal Survives, the Threshold Slips: Small LLM Agents After Quantization and Fine-Tuning](batch-012/Ztx6GtIeKG.md) |
| 313 | Check which precision the theorem restricts. Vary accumulator width and saturation independently of weight precision. | [Complexity-theoretic tradeoffs between precision and expressivity in transformers](batch-012/a0I8jYG8ov.md) |
| 325 | Follow a changed string through parsing, action selection and final outcome. Each transition can absorb the difference. | [QAttrib-MoE: Runtime-Controlled Attribution of Cross-Precision Trajectory Divergence in Mixture-of-Experts Inference](batch-013/dCi1PXcCQT.md) |
| 332 | Vary the generation budget. Separate a higher probability of finishing from a higher probability of being right when finished. | [RAG-QAF: Robust Adaptation and Generalization for Quantization-Aware Fine-Tuning](batch-013/hpBBQBWSIM.md) |
| 339 | Predict what should break when each stage disappears. Slide the transition point while keeping later objectives and budget fixed. | [TurboT2VA: Fast Large-Scale Text-to-Video-Audio Generation via Score-Regularized Consistency Distillation](batch-014/lKwZOLWjjE.md) |
| 347 | A regularized mask can follow the optimizer’s instructions perfectly and recommend poor deletions. Test equal-width swaps after export. | [Q-PAT: Quantization-Aware Pruning-Aware Tuning for Low-Bit Large Language Models](batch-014/oNfc4SjU9k.md) |
| 350 | A shared error pattern can be consistently harmful. Build templates without the target configuration and test new rollouts. | [Shared Residual Geometry Under Adaptation in a Vision-Language-Action Policy](batch-014/qD67x7kVIo.md) |
| 358 | Vary only cross-module normalization. If local solutions stay fixed but capacity moves, test the ranking with equal-cost swaps. | [UDA-SVD: Upstream- and Downstream-Aware Low-Rank Approximation and Adaptive Rank Allocation for LLMCompression](batch-015/tZvulD2yEV.md) |
| 362 | Do candidate targets induce optimizer steps that improve the held-out objective? Compare that ranking to raw state distance. | [Megrez: Reconstructing Intermediate Supervision for Ternary Looped Transformers](batch-015/v2s01DQuOl.md) |
| 369 | Control for margin and gradient norm. Compare actual error directions with per-filter norm-matched random directions. | [Investigating Sample-Level Sharpness as a Curriculum Scoring Function](batch-015/y6dMoHxLTD.md) |

## 3. What is the cheapest decisive control?

[Read chapter 3](../kill-tests.md)

| Queue | Transferable question or lesson | Paper and discussion |
|---:|---|---|
| 29 | Randomize the selected experts within each layer quota, then let every competitor choose its own quotas. | [Owen-Value-Guided Mixed-Precision Quantization for Mixture-of-Experts Models](b/Hyo9CqELcu.md) |
| 47 | Delay the merge without retaining an update. Test whether decay predicts the benefit of retention over delay alone. | [Preserving Updates in Low-Bit Recurrent State Quantization](c/ZnHqRTCr2K.md) |
| 229 | Force each execution path on saved inputs. Counting calls to a wrapper cannot identify which branch ran. | [FreeAttn: Unlocking Native E3M4 for Efficient and Accurate Attention](batch-008/20mdu1pwMq.md) |
| 233 | Before diagnosing overfitting, compare training fit. Distinguish new augmentations of old images from genuinely new images. | [Pinning Visual Paths:Preserving Visual Structure for Ultra-Low-Bit Vision Encoders with Task-Informed Reconstruction](batch-008/55ESL48ES7.md) |
| 235 | At early and late checkpoints compare a derivative, a curvature correction and the actual loss jump on identical coordinate flips. | [Curvature-Corrected Activation Gradients for Binarized Neural Networks](batch-008/5aH1G4WwDg.md) |
| 240 | Match the rotation family to price exact equivalence. Then vary the initialization under a common training recipe. | [Beyond Exact Equivalence: Rethinking Quantization Preprocessing](batch-009/7CxAFHyO1S.md) |
| 243 | Cross quantization granularity with decoder preparation before comparing compressors on a constrained link. | [COMPACT: A UNIFIED FRAMEWORK FOR MULTIMODAL SPLIT LEARNING WITH COMPRESSED ACTIVATIONS](batch-009/7nJpaxcCEv.md) |
| 246 | Fit a linear and nonlinear branch on each candidate adapter. Does the nonlinear branch especially help rotations? | [Beyond Rotations: AuroOFT for Expressive Quantized Orthogonal Fine-Tuning](batch-009/9pJax4F9Cd.md) |
| 248 | Divide accepted disagreements by the number accepted. A small joint probability can conceal high conditional risk. | [The Undetected Damage of Quantization on Retrieval and How to Fix It](batch-009/AeaEhBu0iI.md) |
| 250 | Cross initialization precision with precision at later updates. Log first errors and recoveries. | [The Geometry of Robust Symbolic Computation in Neural Networks](batch-009/BBFrNtanEm.md) |
| 256 | Revisit capacity after quantization and count how often the winning allocation changes at the same bytes. | [Marrying Capacity and Precision for Efficient 2D Gaussian Image Representation](batch-010/CJf168TUPG.md) |
| 261 | Convert a claimed reduction in probes to the exact success count required. An improvement can still miss the threshold. | [How You Build Superintelligence: From Scaling Laws to Construction Laws](batch-010/ELBs8YHQwb.md) |
| 262 | Change only logging frequency and check batch IDs. Then compare the selector with a static list of the very same choices. | [Freeze or Dither: Rounding-Aware Precision Floors for Low-Precision Training](batch-010/FMo2cupFU2.md) |
| 265 | Solve the predicted problem exactly at small scale. A wrong forecast needs a different repair from a poor search. | [Gradient Norms, Not Attention Mass: Cheap Proxies for Layer-Wise KV-Cache Bit Allocation](batch-010/G3Bjxzn3w6.md) |
| 267 | Use the class counts to enumerate possible AUROCs, including ties. Reconstruct any impossible score from individual predictions. | [Temporal Structure in Contrastive EEG Representation Learning: A Controlled Study for Obstructive Sleep Apnea Detection](batch-010/GXwXAz1F9u.md) |
| 269 | Remove the retrieval anchor and test whether the proxy still responds. Name the measured ability only after this control. | [When Per-Head KV Precision Helps: Interactions, Allocation, and Scale Timing](batch-010/Ha1JYBbjAn.md) |
| 271 | Clone a shared input for each consumer. Verify that a disconnected path gets zero attribution. | [Q-WAM: 4-Bit Quantization of World Action Models with Action-Subspace Protection](batch-010/Ixqm6k0cVW.md) |
| 277 | Cross permutation with the choice of grid and inspect the high-distortion tails at each sampling step. | [OrbitQuant: Data-Agnostic Quantization for Image and Video Diffusion Transformers](batch-011/MJE81EQgGk.md) |
| 283 | Append an extreme future token in the same scaling group and test prefix invariance. A triangular attention mask may be insufficient. | [Croissattn: A Complete FP4 Attention Backward](batch-011/OJwZQtHiQF.md) |
| 284 | Hold total step expansion fixed. Shuffle the variance profile, then replace it with a constant. | [Q-Drift: Quantization-Aware Drift Correction for Diffusion Model Sampling](batch-011/Ot6rWMzuu6.md) |
| 289 | Force each group to its final grid at different training stages. Compare predicted cost with actual loss after export. | [RoQAT: A Robust Quantization-aware Training Method for LLMs Extremely Low-bit Downstream Reasoning](batch-011/RQPH4EysHa.md) |
| 294 | Cross threshold shift and gain. Removing a component from the complete system can hide a harmful effect when used alone. | [Bi-IISR: Binarized One-Step Diffusion for Infrared Image Super-Resolution](batch-011/SSidrKtTZ1.md) |
| 298 | Choose calibration pools where entropy and coverage disagree. Carry the comparison through to corrupted accuracy under a clean floor. | [Corruption Robustness in Post-Training Quantization of Vision Transformers: A Calibration Perspective](batch-012/Tb8ZKaLFR9.md) |
| 299 | Calculate how much target information reaches the model. Check outputs and the trivial predictor before trusting a precise ranking. | [PRECISION ENGINEERING AN ACTIVATION FUNCTION](batch-012/W1nwTn1Nsu.md) |
| 303 | Calculate the smallest possible adjusted p-value before choosing the number of independent datasets. | [A Three-Question Evaluation of Simulated Variational Quantum Feature Maps on Tabular Data](batch-012/WX9SD1eUZf.md) |
| 306 | Match update norms using smaller steps. Check whether history still reduces immediate reverse bin crossings. | [Q-MINO: A Minimal-Norm Method for Quantization-Aware Training](batch-012/XPAC09cMfg.md) |
| 310 | Make every uniform solution an explicit candidate. Vary the error model separately from the set of feasible allocations. | [Where Compression Hurts: Function-Space Sensitivity for Mixed-Precision Neural Network Quantization](batch-012/ZVwpjIK0H6.md) |
| 314 | Convert curvature to the expected cost of the actual intervention before comparing scores with different step sizes. | [C-TQIM: Cost-Aware Terminal Quantization for Inversion-Free Diffusion Watermarking](batch-012/a5apIxiOUC.md) |
| 319 | Correct only projected shrinkage. If training still diverges, inspect orthogonal error and resolution by bin. | [Rethinking Shrinkage Bias in LLM FP4 Pretraining: Geometric Origin, Systemic Impact, and UFP4 Recipe](batch-013/bub7HTzeSv.md) |
| 320 | Swap the gradients used for initialization and allocation independently. Repeat those equal-capacity runs across seeds. | [QSpan: Training-Aware Low-Rank Quantization Error Compensation for Fully Quantized LoRA Fine-tuning](batch-013/bvQrd1Nndz.md) |
| 326 | On the same representation compare constrained rounding first and only then change the objective. | [AMS-Quant: Adaptive Mantissa Sharing for Floating-Point Quantization](batch-013/dZVIGLXkqO.md) |
| 327 | Move the precision boundary by one block. Does the instability move with it or stay at the same layer? | [Where the FP4 Pretraining Gap Sits, and Why That Decides What Transfers Across Scale](batch-013/eEicXkAWDk.md) |
| 331 | Remove the training-only helper during evaluation. Include a degenerate predictor to expose a forgiving score. | [SQGen: Structured Quantum Image Generation with Latent-Modulated Quantized Tensor Trains](batch-013/geAguvzv84.md) |
| 333 | Compute bytes per layer before accepting a full-context throughput number. Identify placement and sharding assumptions. | [QKSieve: Query-Key Balanced Mixed-Bit Retrieval for Efficient Long-Context Attention](batch-013/ihD01i4wdi.md) |
| 335 | Inspect both the exported codes and the backward trace before attributing a gain to a gradient rule. | [STE Is Not a Heuristic: A Variational Justification in Quantization-Aware Training](batch-013/ka1v0Eh0AU.md) |
| 344 | Verify what each setting changed at the point of consumption. Preserve the original eviction policy during rescue. | [Deconfounding and Compressing History Memory in Streaming Vision-Language-Action Policies](batch-014/nUSRf6GBns.md) |
| 348 | Restore the worst-approximated groups and a random equal-cost set. Measure errors after the next nonlinearity. | [Gefen: Optimized Stochastic Optimizer](batch-014/pKRT8nTFj6.md) |
| 351 | Compare simulator and deployed outputs on the same examples before crediting the simulator with closing their gap. | [CONTRACT-ALIGNED QUANTIZATION FOR FSS- BASED SECURE TRANSFORMER INFERENCE](batch-014/qUpUiOSDpP.md) |
| 354 | Recompute the reported average from individual task results. Confirm the direction of the curriculum from the executed schedule. | [SP-QAT: Spectral-Preserving Quantization-Aware Training for Extreme Low-Bit Vision-Language-Action Models](batch-014/rj4obAa7ez.md) |
| 357 | Cross adaptation with precision. Compare every prediction to a full-precision model adapted in the same way. | [Test-Time Adaptation of Quantized ViTs via Single-Pass Quantizer-Aligned Recalibration](batch-015/tEPKtV0ypd.md) |
| 359 | Cross fixed and learned queries with static and writable memory. Which benefit actually requires updates? | [MiST: Memory-inspired Token-Efficient Spiking Transformer](batch-015/ttnaG7TM9A.md) |
| 365 | Shuffle edges while preserving degrees and regenerate graph features. Check whether true co-routing predicts joint damage. | [ShadowMoE: Graph-Conditioned Shadow Expert Representations for Mixed-Precision MoE Quantization](batch-015/wrjRMndnIC.md) |
| 371 | Hold output-head coverage fixed while changing granularity. Test signed predictions on an untouched split. | [GraphPTQ: Post-Training Quantization for Graph Models, Memory Savings and Generalization](batch-015/yPW4aTeUq4.md) |
| 372 | Break temporal correspondence with the same frames. Compare a frame-average detector with one that uses temporal order. | [ViGuardQ: Quantized Video Deepfake Detection for Edge Devices](batch-015/yY5TDfUS8V.md) |
| 377 | Derive the largest attainable incumbent probability at exact ties. Count distinct candidates after clipping and saturation. | [Fine-Tuning Low-Bit Models with Gradients in Quantized Code Space](batch-016/zgzxPkapxR.md) |

## 4. What decision is still hard to make?

[Read chapter 4](../demand.md)

| Queue | Transferable question or lesson | Paper and discussion |
|---:|---|---|
| 38 | What information is available without examples? Count the cost of obtaining the aligned base checkpoint. | [Fine-Tuning Leaves Clues: Calibration-Free Quantization via Task-Aware Basis](b/PTL1u5Zn05.md) |
| 234 | Which fixed-state ranking errors actually change closed-loop success enough to alter the build decision? | [Better Fixed-State Fidelity Need Not Improve Closed-Loop Performance in Quantized Neural Policies](batch-008/5R8LqE51Hr.md) |
| 236 | Does the proposed threshold prevent violations on other datasets with fewer excess bits than a simpler rule? | [QuIL: Quantifying Quantization-induced Information Loss in Neural Networks](batch-009/5o52SL4jFx.md) |
| 238 | Will a brief late intervention predict long-run training stability? Compare sustained and delayed interventions on matched seeds. | [The Double-Edged Role of Mean Bias in FP4 LLM Pretraining](batch-009/6xNJZSLSjl.md) |
| 245 | What can a future decoder learn after compression? Test a representation designed for one plausible future use. | [Compress Now, Contaminate Later: One Quantizer for Every Huber Level](batch-009/9LOd0o5L5x.md) |
| 260 | How much quality survives equal time as well as equal steps? Stress the regime where clipping should cause the longest lag. | [ReAdam: Reformulating Adam for Low-Bit Quantization](batch-010/E409U5SSEm.md) |
| 263 | What can the same number of trainable parameters recover with unrestricted placement? Count losses as well as rescues. | [Quality Recovery for Quantized KV Caches via Low-Rank Attention Adaptation](batch-010/FYmK6zNgGt.md) |
| 270 | How much prediction beyond activation frequency does the method buy on new layers, and what does its pilot cost? | [Neural Dynamics as the Composition of Quantized Units](batch-010/IYnHo278PI.md) |
| 274 | When does query information change the best allocation? Compare to a data-only rule after fixing the grouping. | [When Does Query-Aware Quantization Help? From Redundancy In-Distribution to Gains in Multimodal Retrieval](batch-010/KMsf0LA5JG.md) |
| 282 | Can teacher supervision change the code histogram enough to change which hardware mode wins? | [STRIDE: An Efficient SNN Training-to-Deployment Framework on Real-World Vision Tasks](batch-011/OBDZfSiQXp.md) |
| 288 | Does attention drift identify heads worth restoring? Count harmful flips prevented and helpful flips lost on new documents. | [From Hidden States to Probability Measures: Measuring Quantization-Induced Deformation in Large Language Models](batch-011/R0kHnQCcBJ.md) |
| 292 | How often does a selected recipe miss its agreement target? Repeat the selection itself on fresh stratified splits. | [Same Recipe, Different Weights: Quantization and Decision Stability Across Backends](batch-011/SB0L6kLa11.md) |
| 295 | Should persistent state and transient inputs receive different precision? Compare refinements at equal packed bytes. | [TurboQuantConv: Channel-Isolated Incoherence Processing for 3D Convolutions in Video Generative AI](batch-011/T0dqmS8KZ3.md) |
| 297 | Which relevant documents does the more complex route uniquely reach after both systems receive the same adaptation budget? | [Binary Semantic Indexing for Generative Retrieval](batch-012/TMJfwImQGZ.md) |
| 311 | Can someone use a proposed concept name to predict how a clause will respond to an image edit? | [ViLo-TM: Visual-Logic Mapping from Deep CNNs to Tsetlin Machines](batch-012/ZsDGfzVnKt.md) |
| 315 | How much time does each wrong horizon choice cost from the same start? Include failed episodes and common disturbances. | [PaceVLA: Adaptive Temporal Action Quantization in Vision-Language-Action Models](batch-012/aL4SasjCZg.md) |
| 316 | Does a training-free correction reduce the data needed for adaptation? Compare entire learning curves at matched inference cost. | [RotateAttention-FP4: A Unified Training-Free and Data-Efficient QAT Framework for Quantized Attention](batch-013/bCYSwubfWA.md) |
| 321 | Which languages lose after a balanced calibration intervention? Cross calibration corpus with scoring on fixed outputs. | [Who Pays for Compression? The Answer Depends on the Instrument](batch-013/c7mkhvfIBD.md) |
| 329 | What does certifying a ranking buy over simply using it? Hold ranking fixed and measure the value of triggering fallback. | [Quantize the Keys, Audit the Values: Retained-State Certificates for KV-Cache Compression](batch-013/ezYCsakKyn.md) |
| 338 | Which old labels need measuring again? Separate transfer of an optimal budget from the reliability of the measured outcomes. | [Budgets Transfer, Hardness Labels Do Not: Auditing What Survives Quantization of Reasoning Models](batch-014/lIct6Odo0j.md) |
| 343 | Which allocation crosses a real storage limit? Cross allocation unit and score where simple priors favor different choices. | [Structurally Aware Post-Training Quantization of Fourier Neural Operators](batch-014/llZvP967uJ.md) |
| 349 | When does exact token preservation help? Blindly evaluate disagreements and matched agreements, then weight by frequency. | [CellCert: Exact Visual Late-Interaction Retrieval by Adaptive Cellwise Certification](batch-014/q8NAMXFlvG.md) |
| 356 | Which scaling rule predicts unseen sizes and schedules over the excess-loss range that changes investment? | [Are Scaling Laws Universal in Spiking Large Language Models?](batch-015/sN2eYUoWvb.md) |
| 368 | Does the preferred depth order depend on the backend? Compare task gains at equal capacity and test new architectures. | [Depth-Aware KV Cache Compression in Looped Transformers](batch-015/y2leeVD37g.md) |
| 378 | At which duration and thread count should the winning format change? Check intelligibility before timing. | [Single Thread, Real Time: Heterogeneous Quantization for CPU Speech Recognition](batch-016/znwlEJDy1v.md) |

## 5. What is the contribution worth?

[Read chapter 5](../contributions.md)

| Queue | Transferable question or lesson | Paper and discussion |
|---:|---|---|
| 22 | Replay a changing quality requirement with the same memory cap. Count requests that meet both quality and latency. | [IncMoE: Active-Path Precision Increment for Calibration-Free Mixture-of-Expert Quantization](b/DIQey66k9W.md) |
| 37 | Can both optimizers reach the target loss under a common memory ceiling? Let each pick its own microbatch and checkpointing. | [MOSES: Geometric Preconditioning and Hybrid Quantization for Memory-Efficient LLM Optimization](b/PAquDumY4i.md) |
| 226 | Price retrieval, delivery and consumption on the same corpus, with the same response format and an absolute quality floor. | [Quantization Enables Private Dense Retrieval Against Malicious Service Providers](batch-008/1e9jAnBoYb.md) |
| 230 | Price integrated bit use and the maximum reserved width separately. A short high-precision tail may determine peak memory. | [The Precision Complexity of Dithered Adam](batch-008/2QW3xVyZYD.md) |
| 244 | Trace the spatial dependencies and entropy decoding included in the reported time. Separate likelihood evaluation from real decoding. | [HyPIC: Rethinking Residual Representation for Progressive Image Compression](batch-009/8PofdMCZz2.md) |
| 249 | Give each mathematical method the fastest shared layout. Report the independent improvement from batching. | [PANORAMA: Fast-Track Nearest Neighbors](batch-009/B6oc904vwC.md) |
| 254 | Report what gets stored once, what each loop keeps live and how time grows with loop count. | [TEMPO: Temporal Error-Modulated Precision Overlays for Recursive Transformer Quantization](batch-009/Bm4kHyVJWt.md) |
| 258 | Price a mathematical guarantee against after-the-fact feasibility checks. Evaluate the actual arithmetic for violations. | [Preserving Regularity in Finite-Precision Transformer Approximation](batch-010/DQ8EGp92sS.md) |
| 259 | Separate peak memory saved, added control latency and the cost of finding the allocation that produced them. | [HSA: Hierarchical Sensitivity-Aware Quantization for Resource-Constrained Embodied Models](batch-010/DzzRKx58pI.md) |
| 268 | Move the prefetch policy into a common runtime. Count transfer bytes, hits, unpacking and stalls for the same requests. | [TAP-MoE: Task-Aware Profiling for Memory-Efficient Mixture-of-Experts Deployment](batch-010/HALd2iUuls.md) |
| 275 | Time each optimization alone and together on the actual shape distribution. Retain fallbacks and tail latency. | [QFast: Fast Quantized Inference for Robotics Vision-Language-Action Models](batch-010/L1xiufYI8B.md) |
| 279 | Include ambiguous rows that require software resolution. Report arithmetic correctness and total serving cost separately. | [Certified Nonlinear Computing for Scaled FP8 Datapaths](batch-011/N3WWNTcVLT.md) |
| 290 | Hold patches fixed and vary serving independently. Find the output length where the throughput winner changes. | [REPS: Compressed Expert Replacement for Multiversion MoE Serving](batch-011/RTYrjX19YU.md) |
| 291 | Measure the resolution at which traffic spills off chip. Time both designs just below and above it. | [Pairs or Bits: Two Repairs for the Binarized Convolution](batch-011/S20JxS9iW6.md) |
| 302 | Measure how much step time the cheaper optimizer occupies after sharding. Match simulated and native rounding before extrapolating. | [Full-Stack NVFP4: Stable, Role-Aware 4-Bit LLM Pretraining Beyond Linear Projections](batch-012/WVEhEexg1S.md) |
| 304 | Reconcile the compression ratio with bytes per element. Separate payload, metadata and container effects. | [Post-Extraction Compression of Pathology Foundation-Model Embeddings: Storage, Fidelity, and Downstream Utility](batch-012/WyV00BlzED.md) |
| 307 | Build a per-link byte count and compare schedules with equal cumulative traffic. Measure time to a target loss. | [RADeMuon: Provable Resource-Aware Quantized Decentralized Muon via Finite-Step Newton--Schulz Orthogonalization](batch-012/Y6fASRnvyU.md) |
| 308 | Divide profiling cost by the fraction of service time saved. A tiny acceleration can require enormous reuse. | [Layer-wise Sensitivity-aware Sparsity Allocation for Efficient LLM Inference](batch-012/Ydv8uEEheu.md) |
| 318 | Match calibration error to study the mechanism and match unseen quality to measure practical value. | [Observation-Aware QIM for Gaussian Splats](batch-013/bXpH3h8p52.md) |
| 322 | Align coordinate conventions first. Compare cost at the intended target error and number of queries. | [Foundation Neural-Network Quantum States for Molecular Potential Energy Surfaces in Second Quantization](batch-013/cQOT7zd2tr.md) |
| 328 | Pair normal and recovery costs with the actual fault distribution and the storage needed for repair. | [SANAI: BIT-FLIP ATTACK-RESISTANT SECURE NEURAL NETWORK WITH EMBEDDED AND KEYED PARITY](batch-013/envSb2foXZ.md) |
| 334 | Measure time to target at matched peak memory. Optimizer-state savings alone can exaggerate the capacity gained. | [ResQAdam: Residual-Preserving Adaptive Optimization for Memory-Efficient Quantization Aware Training](batch-013/jZIAMQEVr7.md) |
| 337 | Require quality, footprint and speed at one operating point, particularly after a proxy reverses a task ranking. | [Shift-Accumulate Attention: Multiplier-Free Query-Key Products for Transformer Decoding](batch-014/kk4xPkadff.md) |
| 340 | Price mitigation and evaluate residual risk at the intended operating point. Attach separate denominators to zero observed errors. | [The Calibration Set Is in the Checkpoint: How Release Geometry Governs Membership Leakage in Post-Training Quantization](batch-014/lL0RG6hq8D.md) |
| 355 | Race a static cache at equal capacity and quality. Time dynamic reads separately at a fixed read budget. | [Read What Matters: Query-Adaptive Quantization for KV Caches](batch-014/sL7JFiA4c0.md) |
| 360 | Compare the selected count with a tiny grid. Does the method improve throughput or save tuning time at equal throughput? | [LoadMatch: Balancing Memory and Compute Loads in Quantized Models using Speculative Decoding](batch-015/tyokGv9qrV.md) |
| 361 | Price a single specialist and the full set of specialists. Measure how often users select a mismatched configuration. | [SCOPE-Q: ONE-CHECKPOINT QUANTIZATION-AWARE TRAINING FOR CROSS-FRAMEWORK LLM DEPLOYMENT](batch-015/tzL5oGX0QB.md) |
| 364 | Count transfers that can actually be cancelled. Include setup, synchronization and the tail cost of clustered fallbacks. | [Information Limits and Output Geometry for Quantized Attention](batch-015/vy1szamWxJ.md) |
| 367 | Put all required rotations back in the timed path. Use the same activation format that achieved the reported quality. | [SyRA-DiT: Synergistic Reconstruction-Aware Rotation for W4A4 Diffusion Transformers](batch-015/xoueBlu031.md) |
| 373 | Count the traffic required to decide when to stop. Price monitoring separately from the updates it can save. | [Decentralized Personalized Federated Learning with Compressed Messages via Finite-Time Quantized Coordination](batch-015/zHmxUzb4kv.md) |
| 375 | Count only intermediates still written after fusion. Give the higher-precision baseline the same custom reduction. | [Quantization Beyond Matrix Multiplication for Efficient LLM Inference](batch-015/zaMfAiz3m5.md) |
| 379 | Freeze the survivors while varying pass sharing. Then change pruning at fixed layout and test tail latency under contention. | [ONE VOCABULARY PASS, MANY REQUESTS: A STREAM-ONCE OUTPUT-HEAD KERNEL FOR CONCURRENT LLM DECODING](batch-016/zvUKaj1qLw.md) |

## 6. Which assumption might be wrong?

[Read chapter 6](../contrarian.md)

| Queue | Transferable question or lesson | Paper and discussion |
|---:|---|---|
| 224 | Could extra precision make training worse? Cross rounding with backward alignment and measure gradient bias and variance separately. | [How Far Can MXFP4 Go in Pretraining?](batch-008/18UVn4y0SO.md) |
| 228 | Can a conventional representation inherit the quality gain under the same grouping? Reassess arithmetic cost separately. | [CurveFP: Co-Designing Numerical Representation and Product Arithmetic for Language Models](batch-008/1x84XCyHff.md) |
| 231 | Does the module most damaged by rounding also benefit most from replacing a strong baseline? Swap one module at a time. | [What Must Quantization Preserve in Latent World Models?](batch-008/3VSa1Kx7HD.md) |
| 252 | Does responding to detected drift help? Log when the quantizer actually changes and when that change improves the task. | [Post-Calibration Topology Drift Reveals Operator-Dependent Numerical Sensitivity in Quantized Graph Neural Networks](batch-009/BN9TNxcB9N.md) |
| 276 | Is a failed assignment evidence of a precision limit? Solve a small instance exactly before increasing the budget. | [Task-Aware QUBO Allocation for Mixed-Precision Quantization](batch-011/LVON04OMU2.md) |
| 280 | Does agreement between summed perturbations and output displacement survive the last step to task loss? | [RiCoTA: Riemannian Companding Token Autoencoder](batch-011/NPhDWygvtu.md) |
| 286 | Are experts more tolerant or simply perturbed less? Fix routing and rescale injected errors to equal norms. | [Temporal Mixture-of-Experts: Serving Memory that Scales with Active Parameters](batch-011/PZMjP5JEse.md) |
| 293 | Does insensitivity to a global multiplier make calibration dispensable? Scramble timestep assignments before dropping them. | [Quantization-Aware Kalman Estimation for Diffusion Sampling](batch-011/SGpeYjd8rc.md) |
| 296 | Does correcting bias also reduce expected loss? Measure the available bias and the variance cost before scaling up. | [Nonlinear Error Cancellation at Fixed ReLU Rounding Endpoints](batch-012/TI7DwVcwBN.md) |
| 309 | Is the leading eigenvector just the mean direction? Substitute the normalized mean everywhere before paying for decomposition. | [PSG: Preserving Activation Structure for Low-Bit Image Restoration](batch-012/ZCJ8N4y9BC.md) |
| 323 | Should the second compression step be used at all? Allow the selector to stop before it and measure regret. | [CoCaQ: Coupling of Compression and Quantization for Flexible LLM Deployment](batch-013/cc1sddTsQo.md) |
| 330 | Can a weaker statistic win because it can afford more examples? Match preparation time as well as model size. | [BlockFAMQ: Realized-Residual Curvature for Complete-Checkpoint Mamba Quantization](batch-013/gF07Eukddi.md) |
| 341 | When does scheduling change which method wins? A predicted crossover can delimit a mechanism before hardware timing is available. | [Latency and Accuracy Tradeoffs in Spiking Neural Networks](batch-014/liUWwWlga1.md) |
| 342 | Does replaying previously learned settings reproduce adaptation? Compare a type average with per-layer settings on fresh draws. | [Learned Straight-Through Estimators for Binarized Neural Networks](batch-014/llXLPsZe3K.md) |
| 352 | Could a kernel selector win by avoiding its own kernel? Give both systems the same selector and inspect launch shares. | [MINE: Entropy-coded Memory-efficient Inference for Large Language Models](batch-014/qZ9ZyaD9zO.md) |
| 363 | Is good retention evidence of healthy memory? Test a weak second write. The old value can survive because the new one never arrives. | [THE LOW-BIT MEMORY LAW: PRECISION BUYS PROPAGATION, DIMENSION BUYS RETRIEVAL, AND GATING MUST BE STABLE](batch-015/vTzM83OUJn.md) |
| 366 | Before replacing a failing baseline, recalibrate with the same problems in the deployed prompt format. Check other tasks for losses. | [COMPRESS FOR RECOVERABILITY: STREAMED COUPLED CORRECTIONS FOR MOE EXPERTS](batch-015/xP0AsDPofp.md) |
| 374 | Does the best place for higher precision switch across models? Move a fixed window through the trajectory and retest a static format with halting. | [A Tilted Bowl Is Not a Slippery Slope: Compressing Looped Models](batch-015/zaBYeZd24c.md) |

[Companion guide](guide.md) · [Reading log](coverage.md) · [Six chapters](../../core/research.md)
