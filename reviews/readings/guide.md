# What can a rejection teach you before you pick a project?

[Six chapters](../../core/research.md) · [Other 164 catalog rejections](guide-wide.md) · [Reading log](coverage.md) · [What is missing](gaps.md)

**Start with the decision the authors hoped to change.** A researcher choosing between quantization methods might care about a task score. Someone deploying a checkpoint might care about whether it fits. Someone testing an explanation needs an experiment that would come out differently if the explanation were wrong. A review can contain sound advice about one of these decisions and a poor objection about another.

This guide covers **all 181 rejected submissions** tagged both LLM and PTQ in the 2027 catalog. Readers examined 4,792 extracted pages, 569 official reviews and 1,868 other archived notes. Five manuscripts cite missing sections or separate supplements, concerning [precision allocation](batch-004/QwpFlHjX2g.md), [functional reconstruction](batch-005/cNE7lJxw6i.md), [symbol binding](batch-006/l86eXLKuHS.md), [layer roles](batch-007/sdrh9JR3sK.md) and [dynamic precision masks](batch-008/xuj4skIhiZ.md). Some threads refer to absent messages. The catalog labels come from abstracts and include neighboring topics such as temporal sampling. They do not establish that every paper is about numerical quantization or introduces an original idea.

Each row gives **one test or lesson I would take forward**. The wording and grouping are editorial judgments. The linked record separates what the authors set out to do, what each reviewer asked, the response actually available, and what is still unknown. A proposed experiment in the table may never have been run. The row number is the permanent queue position. Each paper appears once for navigation, even when it supports several chapters. Group sizes describe the guide. They cannot measure how often reviewers raised a concern.

## Three ways to read across topics

**When a reviewer asks for a stronger baseline, ask what information the competitor lacks.** [RoleQ](batch-003/QsD8PLNCMA.md) exchanges the layer budgets assigned by two importance measures. [Early readout for CLIP](batch-004/SvI6SwedKB.md) gives the standard readout its own fitted head. [Fragility-aware routing](batch-004/Th5k7KD4ZB.md) adds length to the baseline. In one experiment the useful information lives in the quotas, in the next the fitted incumbent recovers much of the gain, and in the third the proposed feature loses its advantage. Those are three distinct diagnoses. A single comparison with an untouched baseline could hide any of them.

**When a reviewer asks for more data, locate the uncertainty first.** Repeating a stochastic decoding run measures a different source of variation from rebuilding a checkpoint on a new calibration draw. [HeRo-Q](batch-001/92qhqIKIlK.md) makes the difference concrete. In [Accuracy Is Not Enough](batch-004/TzQfv3ingA.md), thousands of outputs reuse 150 questions. In [QKernelBench](batch-004/TwxNTmH7Fu.md), a fresh round still directs human inspection at failures. Before paying for more runs, identify the units that can vary independently and which kinds of mistakes the design can observe at all.

**When a reviewer says the gain is too small, find the decision boundary.** A tiny change can decide whether a long request fits, yet a large average gain on individually tested changes can vanish when they are installed together. [RampQ](b/IQIVM8DEHx.md) needs the memory crossing demonstrated on a real workload. [Contextual Utility](c/W7ENwItdpD.md) needs the value of adjudicating a set measured over a simpler search with comparable cost. Ask which choices differed, what the winning choice saved on those cases, and how often those cases occur.

## Browse by question

- [What is the new idea?](#1-what-is-the-new-idea) · 19 papers
- [Which intuition should I test?](#2-which-intuition-should-i-test) · 30 papers
- [What is the cheapest decisive control?](#3-what-is-the-cheapest-decisive-control) · 50 papers
- [What decision is still hard to make?](#4-what-decision-is-still-hard-to-make) · 34 papers
- [What is the contribution worth?](#5-what-is-the-contribution-worth) · 31 papers
- [Which assumption might be wrong?](#6-which-assumption-might-be-wrong) · 17 papers

## 1. What is the new idea?

[Read chapter 1](../taste.md)

| Queue | Transferable question or lesson | Paper and discussion |
|---:|---|---|
| 18 | Separate dependence on a component, the reason it was selected and novelty over an existing design. | [Quantization-Conditioned Backdoors on Large Language Models via Attention Sinks](a/BXUnpS9Y2b.md) |
| 53 | Distinguish upgrades to arbitrary installed checkpoints from upgrades designed into a new format. | [RECAP: Refine Quantized LLM Checkpoints, Don't Replace Them](c/dqbqIE4Ujm.md) |
| 61 | A patch for an installed checkpoint answers a different question from replacing it. Test weak and strong starting points. | [TReQ: Refitting Output Transforms Without Requantizing Language Models](d/m6tf9gModK.md) |
| 69 | Predicting a curve, choosing a budget and sharing parameters across budgets each need their own test. | [PrismQ: Noise-Aware Resource Allocation for Elastic Post-Training Quantization](d/sF70kBTBO3.md) |
| 85 | Distinguish a frozen downstream predictor, an aligned one and a retrained one when judging recoverability. | [Compressing Protein Language Models: A Unified Benchmark](batch-001/4WBh3S8UYY.md) |
| 97 | Adjacent video example. Track the fraction of missing evidence restored and the fraction that changes the final answer. | [Temporal Quantization for Adaptive Candidate Frame Construction in Video QA](batch-002/ADnB3N5A2D.md) |
| 120 | Is the innovation better precision placement or knowing when to defer a decision? Test deferral at fixed precision. | [Mixed precision inference for Diffusion language models](batch-003/LhoYVUdwzO.md) |
| 125 | Detecting a difference in outputs, having power against an alternative and identifying its cause are separate achievements. | [SCORE: A Model Equality Test for Auditing Black-Box LLM APIs](batch-003/M7toaoVsuU.md) |
| 128 | Separate the best schedule for a required sparse format from whether sparsity deserves its share of storage. | [QUENCH: Prune Iteratively and Quantise Once for Training-Free LLM Compression](batch-003/MfGbNWGAaO.md) |
| 137 | An observation about error geometry can survive a defeat by a simpler representation. | [OPTQ: Quantization Error is Relocated, Not Eliminated](batch-004/R8W4EfG54g.md) |
| 141 | Freeze the integer trace and refit exactly. The new contribution may be when refitting changes later decisions. | [ARSO: Reconstruction-Aware Rounding with Joint Scale Optimization for Weight-Only LLM Quantization](batch-004/SoTY9ukdnI.md) |
| 150 | Distinguish the training objective from the export rule and the format that executes. | [SparRotQuant: Patterned Sparsity-Aware Rotation-Based Quantization for LLM Compression](batch-004/VDdXI0OSRx.md) |
| 160 | Preserve the reversal at equal rank. Credit a particular curvature estimate only after a two-sided comparison. | [IO-SVD: Input-Output Whitened SVD for Adaptive-Rank LLM Compression](batch-005/aS9kIpVJSW.md) |
| 166 | A directional failure may be real even if an ordinary score finds it just as well. | [Where Low Precision Bends Gradients](batch-005/cVoOhvqOiI.md) |
| 184 | Look for a smaller successful subset of stages and evaluate it on domains withheld during selection. | [SpecSpin: Spectral Truncation and Rotation for 4-bit Zero-Shot Time-Series Foundation Models](batch-006/m9Kc3ca0p4.md) |
| 196 | An informative diagnostic becomes a selection method if it predicts unseen bit-width rankings under a fixed budget. | [Scalar Smoothness Is One Point on a Besov Spectrum](batch-007/osd72MlzL5.md) |
| 205 | Can a single pilot predict the remaining curve? Explaining every point after observing it saves no search. | [Scale Sensitivity in Low-Bit Post-Training Quantization: Curvature of the Quantization Error Landscape](batch-007/rxu7UscIWt.md) |
| 209 | Separate detecting a training regime from using retained training history to improve a compression decision. | [Second-Order Delta-Space Saliency: What a Training Run Leaves Behind for Compressing Small Language Models](batch-007/tHh8TREObl.md) |
| 223 | Repeated rediscovery and beating the best alternative search are different claims. Equalize the starting point and feedback. | [QuantForge: Discovering Residual Decompositions for MXFP4 Post-Training Quantization](batch-008/zgXd84JH28.md) |

## 2. Which intuition should I test?

[Read chapter 2](../intuition.md)

| Queue | Transferable question or lesson | Paper and discussion |
|---:|---|---|
| 3 | Keep a held-out measure of capability frequency. Selecting examples that expose failures can overweight rare ones. | [Prompting What Matters: Adaptive Calibration for Data-Free Quantization of Large Vision-Language Models](a/28zRRzqKQA.md) |
| 13 | Annotate rescues, regressions and unchanged traces blind to condition. Illustrations of success alone cannot identify a mechanism. | [Rescue Vector: Bringing Quantized Reasoning Back on Track](a/9RG3pdm8Zw.md) |
| 24 | Can a uniform or shuffled penalty do as well? Compare both the same strengths and independently tuned endpoints. | [Beyond Reconstruction: Fisher-Regularized Post-Training Quantization for LLMs](b/FZvhlChEep.md) |
| 41 | A ratio can grow because the denominator shrinks. Measure actual damage from activation rounding. | [LRSR: Hardware-Friendly Approximation of Per-Element Quantization via Low-Rank Scale Reconstruction](c/RLrEeIx53i.md) |
| 49 | Separate choosing the number of planes per token from knowing which expert benefits within a token. | [BMoEQ: Binary-Coded MoE Quantization with Runtime-Adaptive Mixed-Precision Support](c/c3FJN8d9Wz.md) |
| 77 | Can a better loss approximation leave nearly every scale unchanged? Zoom in on choices that differ. | [SmoothGPTQ: Optimizing Diagonal Scaling for GPTQ Weight-Activation Quantization](batch-001/1AFucgFgEv.md) |
| 80 | Specify whether ties count as a half or a loss before interpreting a win rate below one half. | [When Quantization Preserves Generation but Degrades Verification: A Frozen-Candidate Study across Model Scale](batch-001/34MhzBZmew.md) |
| 84 | Compare full and diagonal metrics on identical errors before and after averaging. Vary order independently. | [KLIQ: KL-Informed Low-Bit Quantization via Attention-Distribution-Aware Fisher-Kronecker Curvature](batch-001/3zKL0tfzM3.md) |
| 95 | Additional evaluations of one checkpoint cannot estimate variation across new calibration draws. | [HeRo-Q: A General Framework for Stable Low Bit Quantization via Hessian Conditioning](batch-001/92qhqIKIlK.md) |
| 96 | An expert can be vulnerable yet gain little from another calibration token. Rank marginal benefits directly. | [HeteroQuant: Resolving Expert Heterogeneity in MoE Quantization via Targeted Calibration](batch-002/A9scGpnqv6.md) |
| 98 | Weight rounding mistakes by their cost near the boundary, then complete the discrete solve from both initial states. | [Rethinking the Quantization Error Lifecycle in LLMs](batch-002/AWj9yXEzcr.md) |
| 111 | For a shared parameter, change one use at a time to reveal which use is costly. | [Byte-Constrained Layer-Wise Quantization with Cost-Normalized Sensitivity](batch-002/EutVjE5fM2.md) |
| 113 | Two detectors can tie and find different cases. Compare their union with one relaxed threshold at equal volume. | [Rescuing Regrettable Rejections: Relaxed Acceptance for Speculative Decoding](batch-002/HfH5Wq5gRi.md) |
| 121 | Measure gaps within the groups that really share a scale. Predict the incremental value of exploiting each gap. | [AdaPivot: An Adaptive Core-Tail Representation for Low-Bit LLM Quantization](batch-003/LjikYVIVEu.md) |
| 124 | Hold first-token salience fixed, vary answer span length and measure survival and distortion together. | [Quantize, Evict, or Both? When Mixed KV-Cache Allocation Pays, and Why its Distortion Proxy Misleads](batch-003/M33a4XnrZE.md) |
| 133 | Restore each path separately on near-tie queries. Watch the rank of the correct answer. | [RAQ-MLA: Role-Aware Quantization for Multi-Head Latent Attention Caches](batch-003/OWsSUwyLyQ.md) |
| 135 | Swap quotas across estimators and randomize choices within quotas to identify the resolution at which a score helps. | [RoleQ: Role-Aligned Scales for Converting Language Models to Ternary](batch-003/QsD8PLNCMA.md) |
| 142 | Train the model's intended readout before crediting access to early features. | [Deeper Is Not Better for Quantized CLIP: Early Readout Recovers Accuracy While Cutting Compute](batch-004/SvI6SwedKB.md) |
| 148 | A successful factual rewrite can reflect giving the same answer too often. Check neighboring facts. | [Edit the Model You Deploy: Quantization Weakens Knowledge Edits Through Their Conditioning](batch-004/UNvzDOYA37.md) |
| 149 | Predict which groups benefit from scaling after rotation before averaging over full tasks. | [OScaR: The Occam's Razor for Extreme KV Cache Quantization in LLMs and Beyond](batch-004/UkH0vfqnDF.md) |
| 169 | Compare both models to one teacher and each to its own numerical reference. Keep an independent task metric. | [HEAT: Faster Fully Homomorphic Inference via Approximations-Weights Co-Adaptation](batch-005/fArqFprckh.md) |
| 174 | Revisit the transform once actual rounding and clipping errors replace the assumed noise model. | [A Unified Hessian-Guided Framework for Post-Training Quantization](batch-005/hxPhcaNOo1.md) |
| 178 | A tiny final cache can coexist with unchanged peak memory. Inspect prefill separately. | [The Memory Cost of Context in Block Diffusion Language Models](batch-006/jnPNPh46Zk.md) |
| 187 | Distinguish reproducing a supplied chain from recalling a learned mapping. Log errors and recoveries by hop. | [The Precision Cliff: An Information-Theoretic Lower Bound on Quantization for Iterative Compositional Retrieval](batch-006/mQ9mqwGRJ7.md) |
| 198 | Does a robust operating point imply an accurate error model? Compare candidate rankings after each perturbation. | [IMC-CLINIC: Coupled Loss-Informed Newton Iterations for Clipping in Analog In-Memory Computing](batch-007/qKZewFbAXh.md) |
| 201 | Track the advantage of a shared basis through fitting, vector quantization and task evaluation. | [CLASP: Cross-Layer Active-Subspace Pooling for Quantized Mixture-of-Experts](batch-007/qo5076s7Xg.md) |
| 211 | A reorder can change quantization neighbors. Compare masks on the same layout before optimizing each layout. | [Distill Globally, Train Locally: Error-Localized Recovery for 4-bit LLMs](batch-007/uG51pMvR1g.md) |
| 214 | A wrong magnitude can preserve ordering. Test equal-cost swaps where sign cancellation changes the choice. | [SignRoundV2: Toward Closing the Performance Gap in Extremely Low-Bit Post-Training Quantization for LLMs](batch-007/wHrRhsSB8Q.md) |
| 217 | Separate insufficient samples from missing domains. Choose regularization against held-out compensation loss. | [ReSC-Q: Residual-Aware Reliable PTQ with Shrinkage-Controlled Compensation](batch-008/xYATh2U73h.md) |
| 221 | Test whether a smooth objective ranks deployable transforms once runtime scale constraints are restored. | [OSFP4: Joint Optimization of Diagonal Smoothing and Block Scales for NVFP4 Quantization](batch-008/yCofSMItv9.md) |

## 3. What is the cheapest decisive control?

[Read chapter 3](../kill-tests.md)

| Queue | Transferable question or lesson | Paper and discussion |
|---:|---|---|
| 4 | Cross compensation with extra zero points before and after rotation. Does the advantage survive removal of the tails? | [CAJQUANT: LARGE LANGUAGE MODEL QUANTIZATION VIA COMPENSATION-AWARE JOINT GRID SELECTION](a/2hbehF9EBG.md) |
| 9 | Count how many tokens actually influence initialization. Redraw examples when the effective count is small. | [Searching the Quantized Weight Space for Adaptation: Task-Aware Joint Quantization and Low-Rank Initialization](a/7AWQLrUQ0R.md) |
| 19 | Cross repair timing with fresh versus stale calibration inputs at fixed visits, then at equal time. | [When Timing Matters: Interleaved Cross-Block Post-Training Quantization](a/BidbgdJ7Vv.md) |
| 23 | Give every search and weighting variant the same inexpensive refit. | [QUASAR: Lowering the Loss Floor of Quantization-Aware Training with Loss-Aware Reconstruction](b/Dhg6TEC1WG.md) |
| 32 | Compare the selected training tokens with random sets matched on prefix length, uncertainty and reward. | [Beyond Full Imitation: Direction-Guided Quantization-Aware On-Policy Distillation](b/L9KtDDbUfr.md) |
| 44 | Fix transition counts within each group and step. Randomize only the identity of coordinates that move. | [Beyond Shadow Weights: Quantization-Aware Training as Quantized-Endpoint Descent](c/VQXQTBmP5X.md) |
| 59 | Switch off each use of a shared statistic separately. One use can hide an effect of the other. | [QuMix: Query-Guided Mixed-Precision KV-Cache Quantization for Block Diffusion Language Models](d/lNkc5LGSt4.md) |
| 63 | At an identity setting, derive what can still vary and inventory the branches actually executed. | [Beyond Modality Importance: Token Routing Attention for Multimodal LLM Quantization](d/mJmUiHJyf9.md) |
| 78 | Replay fixed choices to isolate the cost of deciding. Measure rare mistakes conditional on the decision. | [The Fixed Cost Is Worth Cutting: End-to-End Speedups for Activation-Sparse LLMs](batch-001/2JHUz2a27I.md) |
| 82 | When there are only twenty schedules, enumerate them and include a fixed late-stage rule. | [LoopQuant: Accurate and Efficient Post-Training Quantization for Looped Transformers](batch-001/3lIONcNrDu.md) |
| 83 | Give the shared transform the same search budget as the specialized one. | [UniQ: Modality-Aware Post-Training Quantization for Unified Multimodal Models](batch-001/3oLO4KQuhU.md) |
| 86 | Inspect parameter differences to confirm that every treatment actually ran. | [FidelityQ: Preserving Predictive Fidelity in Ultra-Low-Bit Language Model Quantization](batch-001/5WbHJ1SWCZ.md) |
| 88 | Cross frozen reference choices with model versions. Refit twice on an unchanged model to estimate selection noise. | [Interventional Commutativity: Effect Preservation and Reference Selection](batch-001/6g7ZKY3FFp.md) |
| 93 | Trace repeated table entries to exact configurations and run IDs before inferring replication. | [IUC: Intersection--Union Correction for Quantization-Activated Attacks on LLMs](batch-001/8rRLc5sCxL.md) |
| 94 | Shuffle token assignments while preserving the coefficient distribution to isolate the value of assignment. | [OPQ: On-Policy Quantization for Low-Bit Large Language Models](batch-001/91Q3RaHTYz.md) |
| 100 | Price disagreements between selectors. Randomize protection separately at fixed counts and positions. | [Blaze: Block-Level Adaptive KV Quantization Guided by Attention](batch-002/AhbiH9yiFo.md) |
| 103 | Shuffle the identity of shared channels while preserving union size and rotation budget. | [COTQuant: Cross-Modal Orthogonal Transform for Large Vision-Language Model Quantization](batch-002/CBPEC3Kbtv.md) |
| 105 | Replay the deployed zero-point arithmetic. Compare integer and floating offsets under identical grouping. | [OffQ: Taming Structured Outliers in LLM Quantization by Offsetting](batch-002/CvRKdl4k2w.md) |
| 109 | Destroy channel persistence by rearranging extremes across tokens while preserving the token values. | [DUALQUANT: Dual-Scale Calibration-Free Weight-and-Activation Quantization for LLMs](batch-002/DuDwRhNU6j.md) |
| 110 | Force the stronger optimizer to accept the rival's constraint. Does it still choose better allocations? | [JoLT: Near-Lossless KV Cache Compression via Joint Rank-Bit Allocation](batch-002/EpP44Vczot.md) |
| 116 | Count nonzeros actually used after compensation. Valid storage patterns can waste available positions. | [Prune-Quantize-Prune: Towards Better Joint Model Compression by Getting Free Sparsity from Symmetric Quantization](batch-003/ITI0eC0Jwe.md) |
| 117 | Match the weight layout to isolate adaptation, then allow the dense competitor its preferred layout. | [AWSLQ: Activation-Wise Sparse-Ladder Quantization for Accurate W4A4 Single-Load Decoding](batch-003/J7Z6E1aisY.md) |
| 126 | Give analytical and empirical scales the same region labels. Compare regret against direct minimization by tail weight. | [Theoretically Scaled Quantization: A Data-Free Analytical Framework for LLMs](batch-003/MB117f2ICa.md) |
| 129 | Change one tensor class at a time and count how many discrete scales switch at all. | [MXAttention: Data-Free Optimal Scaling and Pre-Normalization Quantization for MXFP4 Attention](batch-003/NVmypKWAd2.md) |
| 138 | Freeze the producer and vary the consumer. Compare absent, helpful and plausible but wrong inputs. | [Quantize the Team: Joint Quantization and Topology Adaptation for Multi-Agent LLM Systems](batch-004/RNiZTqGvp7.md) |
| 139 | Remove the familiar ingredient, then start from that ingredient alone and add the proposed step. | [TempoQuant: Timestep-Aware Calibration for Post-Training Quantization of Masked Diffusion Language Models](batch-004/RlWsMbYAy8.md) |
| 140 | Test a shared coefficient on two components with very different allowed errors before invoking a per-component guarantee. | [G$^2$PTQ: Improving LLM Post-Training Quantization with Generalized Gradient Compensation](batch-004/SHyLNNoz46.md) |
| 143 | Recollect inputs after upstream changes. Compare choices made independently with their performance when applied together. | [BTT: Quantizing Diffusion Language Models via Block-wise Token Transformations](batch-004/SycfZ4UmJD.md) |
| 146 | Independently audit accepted outputs, including those where both judges agree. | [QKernelBench: Benchmarking LLMs for Quantized GPU Kernel Generation](batch-004/TwxNTmH7Fu.md) |
| 153 | Include zero points in the byte count before claiming a matched-speed comparison. | [BRACE: Error-Guided Mixed-Precision LLM Quantization Without Backpropagation](batch-004/XnF8RSUPxE.md) |
| 157 | Freeze group scales and calibration samples before attributing changes in integer assignments to rounding. | [An $\alpha$-Law for Scale Multipliers in Low-Bit Post-Training Quantization](batch-005/ZQepYgzoGR.md) |
| 161 | Start both arms from the same full prompt and disable extra tokens before adding refresh. | [iKVC: Inference-Time KV-Cache Correction for Quantized LLMs in Long-Horizon Tasks](batch-005/bhD9D7FTiM.md) |
| 162 | Give every method the same search budget and utility target. Freeze checkpoints before measuring durability. | [Forgetting That Sticks: Quantization-Permanent Unlearning via Circuit Attribution](batch-005/bueqgdoyyD.md) |
| 164 | Freeze the candidate pool before comparing objectives. Change it deliberately and check if the ordering holds. | [Beyond Local Error: Functional Reconstruction for Vision-Language Model Quantization](batch-005/cNE7lJxw6i.md) |
| 167 | Swap only disputed heads at fixed bytes on the same images across new calibration draws. | [HeadGuard: Selective Head Protection for Low-Bit VLM KV-Cache Quantization](batch-005/e1LpPIjhQW.md) |
| 173 | Set strength on a separate split. Score semantic behavior independently of lexical indicators. | [Activation Steering under Low-Bit Quantization: A Geometric Perspective on Degradation and Recovery](batch-005/h57duZqLOr.md) |
| 175 | Compare linear and squared weights directly and isolate their effect from the underlying compression scheme. | [Second-Order Modality-Expert Joint Quantization for MoE VLMs](batch-005/iwAO151cah.md) |
| 179 | Exchange the module rankings, then the channel rankings. Check which changes move targeted and untargeted tasks. | [HiCAP-Q: Hierarchical Capability-Aware Mixed-Precision Quantization for Large Language Models](batch-006/ks9OjFC5hZ.md) |
| 180 | How often does an added objective change the calibrated model? Record identical outcomes by seed. | [Does Quantization Preserve How Language Models Answer? Causal-Equivariant Quantization for Symbol-Binding Circuits](batch-006/l86eXLKuHS.md) |
| 186 | Replace discrete scales with continuous ones to separate scale alignment from grouping. | [Gamma-Aware Block Rotations for MXFP4 LLM Quantization](batch-006/mHLERvJE8P.md) |
| 191 | Replay unchanged controls and separate immediate operator error from later recovery in training. | [Pretraining Transformers with Quantized Softmax in Attention](batch-006/nJGXlsplVB.md) |
| 194 | Give a single source two restarts with identical refinement before crediting diversity of sources. | [Error-Guided Refinement and Composition for LLM Quantization](batch-006/o9aMmEdpyD.md) |
| 197 | Separate finding new solutions from learning through them. Vary which solutions enter training. | [QCRL: Quantization-Consistent Reinforcement Learning for LLM Reasoning](batch-007/pX7KzJPRpY.md) |
| 200 | Cross the initial deficit with the repair budget, then compare actual packed bytes against dense alternatives. | [ReAlignQ: Post-Compression Refinement for Joint Sparsification and Quantization of LLMs](batch-007/qc0IiOjoyz.md) |
| 202 | Change coordinates inside the same subspace to detect lost optimizer history before changing the subspace. | [ZO-Act: Efficient Zeroth-Order Fine-Tuning via One-Shot Activation-Informed Low-Rank Subspaces](batch-007/qy0AJWUh1L.md) |
| 206 | Shuffle extra scales among identical shapes and give competing search methods equal budget. | [AutoQS: Automated Quantization Strategy Design with Large Language Models](batch-007/sPAEy9VbRn.md) |
| 210 | Compare different acceptance criteria on identical proposed changes at fixed masks and bits. | [BEYOND LOCAL RECONSTRUCTION: GEOMETRY- PRESERVING OUTPUT ALIGNMENT FOR BINARY LLM QUANTIZATION](batch-007/u7THv0qTCi.md) |
| 216 | Compare adaptive coordination with lending spare memory by remaining length alone. | [Coordinated Mixed-Precision KV Cache Quantization for Efficient LLM-based Multi-agent Systems](batch-008/x9qK9ehqNi.md) |
| 219 | Match probe work, verify state restoration and compare with random turnover before crediting a dynamic ranking. | [Auditing Dynamic Sensitivity-Selective Quantization For Low-Precision LLM Reinforcement Learning](batch-008/xuj4skIhiZ.md) |
| 222 | Swap experts across the cutoff and compare native offsets with centered margins on held-out cases. | [MDMixQ: Modality-Decoupled Mixed-Precision Quantization for Multimodal MoE Compression](batch-008/yqb7fK5WNq.md) |

## 4. What decision is still hard to make?

[Read chapter 4](../demand.md)

| Queue | Transferable question or lesson | Paper and discussion |
|---:|---|---|
| 7 | Measure numerical drift at unchanged precision before calling new failures lost capabilities. | [The Butterfly Effect in Large Language Model Quantization](a/5oSJKHhm1N.md) |
| 25 | Which isolated repairs survive installation as a set? Predict failures under a new background before testing. | [The Misallocation of Precision in Quantized Language Models](b/FvwT42QPDE.md) |
| 42 | Cross-evaluate two fitted allocations on both outcomes within baseline margin bins. Does selective protection transfer? | [How Much do Language Models Regurgitate under Post-Training Quantization?](c/TDcosiMqmF.md) |
| 45 | At equal search work, how much does direct verification save over adding predicted gains? | [Contextual Utility of Quantization Moves in Extreme Low-Bit LLMs](c/W7ENwItdpD.md) |
| 56 | How much history must be stored and how much must be read? Hold each fixed in turn. | [QEvict: Retain Broadly, Read Selectively for Long-Context Decoding](c/igRGXSgcwT.md) |
| 64 | Count use of new actions, changes in selection under the same actions, and the cost of those changes. | [Configuration-Valued Expert Importance for Mixed-Precision Quantization of Multimodal Mixture-of-Experts](d/nVAjpjQ5y1.md) |
| 70 | Separate repeated writes from long inputs. Measure live state and feasible requests as well as encoded bytes. | [DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization](d/uo5OpAXPn0.md) |
| 87 | Can a system preserve state through a pause, finish by a deadline and satisfy a peak power limit? | [Async-SNN: Efficient Spike-Driven Large Language Models with Asynchronous Computing Paradigm](batch-001/6Ec8ltjjAk.md) |
| 91 | Measure both requested and unwarranted refusals on generated responses and track each changed decision. | [SafeQ: Safety Alignment Preserving Post-Training Quantization for Language Models](batch-001/70RbLmZVvW.md) |
| 101 | Does a repair generalize to independently reserved examples within each slice it targeted? | [QGATE: Counterexample-Guided Precision Patching of Quantized LLMs with Fail-Closed Slice Reporting](batch-002/Al2c9FzOI7.md) |
| 104 | Does an expanded grid transfer? Lock its endpoint in advance and measure regret on a fresh family. | [RCDQ: Reference-Guided LLM Quantization with Interleaved Continuous Compensation and Discrete Decisions](batch-002/CdlOGvKKE3.md) |
| 112 | What happens among triggered cases, nearby retained cases and mixed requests? The global mean can conceal all three. | [Inference-Time Machine Unlearning via Gated Activation Redirection](batch-002/FjGiCaa2p1.md) |
| 118 | Given the same bytes and backend, should we spend them on channels, rank or higher precision? | [RESCOM: ACTIVATION RESIDUAL COMPENSATION FOR LARGE LANGUAGE MODEL QUANTIZATION](batch-003/KzeQR3Rqgi.md) |
| 119 | Separate stopping behavior on shared prefixes from rollout length and total cost to a common training target. | [Tail-W4: Predictive Precision Scheduling for the Long Tail of RL Rollouts](batch-003/LfMs6G4Duf.md) |
| 122 | Is the problem poor source coverage or a narrow search subset? Vary them independently at equal tokens. | [When Lower Reconstruction Loss Hurts: Distributionally Robust Refinement for Low-Bit LLM Quantization](batch-003/Loi7z1kAY2.md) |
| 127 | Which changes in risk actually cross integer allocation boundaries? | [Role-Aware Quantization for Reliable Transformer Inference](batch-003/MLakehNzt0.md) |
| 132 | What performance survives at a fixed false-alarm rate, with and without a trusted reference? | [Widening the Gap: Exploiting LLM Quantization via Outlier Injection](batch-003/OVlOj6bcY0.md) |
| 136 | How much computation does a predictor need to win? Repeat with a neutral candidate bank. | [PACE: Precision Allocation with Cost Estimation for Mixed-Precision Quantization](batch-004/QwpFlHjX2g.md) |
| 147 | How often is an answer both correct and usable? Recover the intersection and track both outcomes on the same items. | [Accuracy Is Not Enough: Measuring Instruction-Following Stability Under Post-Training Quantization](batch-004/TzQfv3ingA.md) |
| 152 | Can a score select a transformation that beats equally funded search on untouched text? | [Understanding LLM Quantization through Activation-Guided Compensation and Orthogonal Residuals](batch-004/WeBggKgUhn.md) |
| 155 | Can a proposed diagnostic distinguish a coordinate mismatch from ordinary changes of calibration sample or damping? | [Curvature Is a Budget: Coordinates Before Resolution in Second-Order Quantization](batch-004/Y8FCOF7hj9.md) |
| 156 | Does a preserved ranking retain recall at the old threshold and detect actual failures at a fixed false-positive rate? | [Frozen Input-Harm Probes under Compression: Retained AUROC Does Not Mean Retained Refusal](batch-005/Y8x0hfaJmc.md) |
| 165 | Does protection save multi-step solutions specifically, or an equally difficult set of ordinary predictions too? | [Quantization for Reasoning Preservation in Small LLMs](batch-005/cNmQQbumsi.md) |
| 171 | How often do accepted updates fail on an independent split as the acceptance margin increases? | [SparseDiag: State-Dependent Diagnosis and Repair for Low-Bit Large Language Models](batch-005/gcXYUSLhNC.md) |
| 172 | Report cost errors among selected configurations separately. Selection can favor underestimated costs. | [Hardware-Aware Language Model Quantization For A Many-Core AI Inference Accelerator](batch-005/gpqH98THyv.md) |
| 182 | Count retries, completion time and correctness per assigned task. Faster individual actions may induce more actions. | [KVarN: Variance-Normalized KV-Cache Quantization for Improved Reasoning in LLMs](batch-006/lOAjZwcSJk.md) |
| 189 | How well do rare groups transfer? Separate recurring outliers from transient ones at the intended link speed. | [Focus Calibration for Ultra-Low-Bit All-Reduce in Bandwidth-Constrained Collaborative LLM Inference](batch-006/mxGIkpABn7.md) |
| 190 | How often does an inexpensive screen discard every near-optimal candidate? Measure the resulting loss. | [Loopy: Low-Bit Quantization Framework for Looped Language Models](batch-006/mxQL37KqBY.md) |
| 193 | Is robustness to an unknown quantizer worth its cost? Include a zero-cost fallback and log when it wins. | [Off-Diagonal Hessian Sensitivity for Post-Training Quantization of Large Language Models](batch-006/nYra38pdbe.md) |
| 195 | Does the preferred recovery corpus change with the target task? Give the reference equal decoding search. | [Beyond 4 Bits: Data-Centric Post-Training Quantization and Recovery](batch-006/oV9tZGWLEy.md) |
| 204 | Can pairwise effects predict triples? Measure all orders of a small held-out set and test both feasibility and regret. | [PipeSearch: Buying Composition Labels Only Where They Change the Pipeline](batch-007/rPwh8vaDni.md) |
| 208 | Does distillation recover general ability or compensate for a poor allocation? Cross both at equal realized bytes. | [ByteKV: Reusable KV Cache Compression via Bit Allocation and Model Adaptation](batch-007/seKHg9ZiYL.md) |
| 213 | When do disputed keys matter? Measure the cost of a precision swap conditional on the values retrieved. | [Think Global, Act Local: Efficient KV Cache Quantization via Global Prefill Calibration of Early Decoding](batch-007/vp7YLGcPO4.md) |
| 218 | Where are ranking errors costly? Exchange nearly tied upgrades at the chosen budget boundary and measure regret. | [CostBit: Candidate-Cost-Informed Bit Allocation for Post-Training Quantization of LLMs](batch-008/xbMYkksdsK.md) |

## 5. What is the contribution worth?

[Read chapter 5](../contributions.md)

| Queue | Transferable question or lesson | Paper and discussion |
|---:|---|---|
| 10 | Require an intermediate precision option and price both copies of the cache at the same memory budget. | [ThriftAttention: Selective Mixed Precision for Long-Context FP4 Attention](a/8LqHKWRyvw.md) |
| 30 | Demonstrate fit and preserved quality on the same device, checkpoint and request stream. | [RampQ: Quantizing What Recovery Cannot Fix for Mixed-Precision LLM Quantization](b/IQIVM8DEHx.md) |
| 31 | A local slowdown and little end-to-end change can coexist. Price the operator's fraction of request time. | [ScaleSweep: Accurate NVFP4 Post-Training Quantization of LLMs via Block Scale Initialization](b/Ka6SGUebh5.md) |
| 58 | Check physical timing limits, then collect every figure used in the deployment claim in one configuration. | [TTQ: Activation-Aware Test-Time Quantization to Accelerate LLM Inference On The Fly](d/klXcnEEMjl.md) |
| 74 | A cheaper working recipe may justify adoption while leaving the distinctive ingredient unproven. | [H-Scale: Hessian-Guided Scale Refinement for NVFP4 Sub-Byte LLM Inference](d/ypARYhkNKF.md) |
| 76 | Distinguish speed at fixed live state from capacity at fixed memory. Evaluate quality on the path actually timed. | [LSMXQ: Layerwise Salience-Aware Mixed-Precision Quantization for Efficient LLM Inference](batch-001/0ucx7j6l6g.md) |
| 79 | Compare absolute task scores alongside the mean of recovery ratios. Weight tasks by intended use. | [Towards Dense Capability Recovery of Ternary Quantized LLMs](batch-001/2j2PCoIKdi.md) |
| 81 | Retest the motivating failure after a baseline correction and compare each stage against the same control. | [ARGUS: Seeing Beyond the Kernel in Stage-Aware NVFP4 Attention](batch-001/3aVpu9xxJQ.md) |
| 89 | Report time to a fixed reward with rollout, refresh and synchronization all enabled at the quality-test length. | [INT8-RL: Training--Inference Co-Optimization for Quantized Rollouts on Ascend](batch-001/6n5OgsGBuJ.md) |
| 92 | After a correction, distinguish changed margins, changed explanations and changes in which models were tested. | [QALF: Deployment Error as a Regularizer for Quantization-Aware Low-Rank Factorization](batch-001/8B6NUKPU4m.md) |
| 99 | Hold payload fixed to isolate timing, then let each rival spend the total bytes in its preferred way. | [Calibration Timing and Model Sensitivity in Rotated KV-Cache Quantization](batch-002/AYT3Kmxq8y.md) |
| 102 | A gain for one rounding algorithm cannot provide an uncertainty estimate for the margin of another. | [Improve MXFP4 Quantization via Inter-block Permutation and Micro-block Givens Rotation](batch-002/BZAhEGxrVx.md) |
| 108 | Charge the search over discarded data. Give random calibration the same GPU time on first use and on reuse. | [Not All Calibration Data Are Equal: Optimizing Calibration Data for Post-Training Quantization](batch-002/DC8YwjcpYE.md) |
| 114 | A policy that ties with abundant data might still save examples. Price those savings against live switching costs. | [RetryPrec: Precision as a Retry-Time Resource under an External Verifier](batch-002/ICN47EWhiX.md) |
| 115 | Separate a diagnostic restoration from an implementable correction with real bit and compute costs. | [Analysis of MXFP4 quantization error for LLM reinforcement learning: reducible bias, recoverable deadzone, and an irreducible error](batch-002/ICmOwVeKGi.md) |
| 130 | Include repeated reference runs and the cost of finding a feasible format in a guarantee of savings. | [Faster Block-Diffusion Serving with Distribution-Free Risk Guarantees](batch-003/NiWmXUJdg7.md) |
| 131 | Test whether decisions changed by a more expensive bound repay its scheduling cost. | [MxQBound: Efficient Mixed-Precision Quantization for MoE-LLMs Guided by Expert Importance and Error Bound Guarantees](batch-003/NveQO5VAGV.md) |
| 134 | Compare deriving a weaker ranking for free with storing a better one at its actual encoded size. | [SenSeed-LLM: Sensitivity-Aware Secure Seed-Based Weight Quantization for LLMs](batch-003/Ph27mG8Pfd.md) |
| 144 | What searches does an accurate ranking eliminate? How many useful outputs does a smaller circuit deliver per unit area? | [Density-Matched Power-of-Two Quantization: Allocating Logarithmic Levels for Multiplier-Free LLM Inference](batch-004/TH1X1ziwZc.md) |
| 151 | First price the code at fixed reconstruction, then let the cheaper code reinvest the saved bytes. | [EntroPack: Fast and Accurate Entropy-Coded Weight Compression at Arbitrary Bitrates](batch-004/WNTHArc3s0.md) |
| 154 | Count dense transforms beside the weights they protect. Factoring them also changes what search can find. | [Shared or Independent? A Controlled Study of Transform Search in LLM Quantization](batch-004/Y0lMnZf9XH.md) |
| 158 | Find the batch size where adding sparse and low-rank terms stops paying for itself. | [QSLR: A Quantized + Sparse + Low-Rank Decomposition of LLM Weights](batch-005/ZR9OJLbqQN.md) |
| 163 | Vary reserved length at fixed output demand to measure when a cheaper tail pays for its gate. | [TEMPO: Temporal and Positional Precision for Diffusion Language Model Agents](batch-005/cBuI0SFIZL.md) |
| 168 | Price disk storage, memory kept ready for the next request and the time it takes to switch separately. | [CoNestQ: Coordinated Nested Quantization for Low-Bit LLM Deployment](batch-005/eyzI4kSOHR.md) |
| 170 | Compute how many uses repay setup. A resolved efficiency objection can leave a novelty objection intact. | [RATIO: Reasoning Analysis and Token-level Inference Optimization for Quantized Reasoning Models](batch-005/gXM4AMGLZF.md) |
| 177 | Divide extra prefill time by the per-token saving to find the shortest answer that breaks even. | [BitLadder: Bit-Level Selective Loading of the KV Cache for Efficient Long-Context LLM Inference](batch-006/jdbTopkRnn.md) |
| 181 | Rebuild solely from shipped artifacts. Exact agreement can coexist with an unacceptable runtime. | [ESPTQ: Post-Training Ternarization of Weights and KV Cache for Eliminating Per-Element Multiplications](batch-006/lJj9QgYW2w.md) |
| 185 | A faster route to the same accuracy is a contribution. Compare time after common scale tuning. | [SchurQuant: Groupwise Discrete Optimization for Layer-Wise LLM Quantization](batch-006/mBjfVGFp8m.md) |
| 188 | Compare quality at equal bytes and then throughput at equal quality, including offsets and fusion. | [D-Quant: Driftable Entropy Coding for KV Cache Quantization](batch-006/mg9hCSolvk.md) |
| 192 | Use an exact solve as a reference. Does cheaper search match it with the same objective and interleaving? | [PiSO: Scale Optimization in Post-Training Quantization](batch-006/nS6Whua0UL.md) |
| 199 | Spend the same startup budget on longer high-precision generation. Time the first usable answer. | [TraceKV: Signed Error Feedback for KV-Cache Quantization](batch-007/qSAFcuWbeQ.md) |

## 6. Which assumption might be wrong?

[Read chapter 6](../contrarian.md)

| Queue | Transferable question or lesson | Paper and discussion |
|---:|---|---|
| 1 | Does minimizing dispersion protect the range? Inspect the worst case allowed by the bound at the deployed group size. | [CAPQuant: Covariance-Aware Partitioning of Activation Channels for 4-bit LLM Quantization](a/0AcdxhyVou.md) |
| 17 | Does the guarantee survive a different quantizer? Cross each transform with each rounding rule. | [WUSH-KV: KV Cache Quantization with Data-Adaptive Transforms](a/BQw5Oc71cg.md) |
| 39 | A fold that preserves the full-precision function can change what gets rounded. Vary one block count in place. | [SoloQ: Calibration-Free Quantization for Diffusion Language Models](c/QPdhwnOh9a.md) |
| 52 | Cross calibration for configuration choice with calibration for fitting. Which use requires representative data? | [PPCC: Price-Preserving Calibration Coresets for Post-Training Quantization](c/dbB7Ni8kVL.md) |
| 90 | Does the effect follow label reuse under another perturbation of similar severity? | [Quantization-Induced Decision Changes Have Regime-Dependent Intervention Spectra](batch-001/6t1egKiB0v.md) |
| 106 | Derive the storage ceiling implied by the mask before extrapolating lossless savings to fewer bits. | [PICO: Lossless Compression Stacked on Pruning and Quantization for Efficient LLM Inference](batch-002/CzIctGOUNV.md) |
| 107 | Even lower final-logit error can accompany worse perplexity. Test the choice using the loss the user pays. | [SCOPE: From Analytical Scale Oracles to Candidate Scale Search for NVFP4 Quantized Training](batch-002/CzwnhuTaBw.md) |
| 123 | Does a locally cleaner cache cause less downstream damage? Change the training recipe and check the direction again. | [When Cleaner Caches Break: Training Recipes Shape MLA Cache Quantizability](batch-003/LxwIDZer16.md) |
| 145 | Does the proposed signal add anything after conditioning on prompt length and ordinary loss? | [Fragility-Aware Adaptive Routing for Quantized Mixture-of-Experts Serving](batch-004/Th5k7KD4ZB.md) |
| 159 | Does a smaller range always mean smaller error? Compare both the cheapest rule and the strongest search. | [NADA: Unlocking Fast and Accurate NVFP4 PTQ through Distortion-Aware Optimization](batch-005/ZYfgzNZN0r.md) |
| 176 | Does the hierarchy beat merely preventing overspending in a few groups? Inspect final masks after constraints. | [Channel-group Hierarchical Allocation for Mixed Precision](batch-006/jKVexf3iJ2.md) |
| 183 | Does recency matter once the histogram of allocated bits is fixed? Shuffle the assignment. | [Never Evict Always Taper: A Static Logarithmic Bit-Width Schedule for KV Cache Quantization](batch-006/lgfSKz6HSS.md) |
| 203 | A slower decoder may win if it avoids offloading. Measure throughput at the largest feasible workload for each. | [HyperQuant: A Near-Entropy-Optimal Lattice Quantization Pipeline for Large Language and Diffusion Models](batch-007/rHJLwXYerC.md) |
| 207 | Can a held-out local gain harm the model? Transplant one block and track drift and answer margins downstream. | [FROM ATTENTION SENSITIVITY TO LAYER ROLE: REVISITING MIXED-PRECISION QUANTIZATION OF TRANSFORMERS](batch-007/sdrh9JR3sK.md) |
| 212 | Can ignoring cancellation improve robustness after rerouting? Compare pairs with equal predicted cost. | [BitsMoE: Cost-Aware Bit Allocation in Spectral Space for MoE LLM Quantization](batch-007/uXnqTBzXlz.md) |
| 215 | A ranking at one severity need not predict the value of the next bit. Test swaps under a quantized prefix. | [CurvProbe: Damage Has Two Factors, and the Checkpoint Sets One](batch-007/x5uT9IMk34.md) |
| 220 | Does explicit mean removal help after a transform already disperses the constant direction? | [CentriQ: Calibration-Free Quantization of Diffusion Transformers via Exact Mean Centering](batch-008/y5hvGgjglI.md) |
