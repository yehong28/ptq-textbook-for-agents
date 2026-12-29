# Core methods in the textbook

[Book I](../../textbook/post-training/README.md) · [Book II](../../textbook/qat-finetuning/README.md) · [Conference walkthroughs](../README.md) · [Downloadable catalog](catalog.tsv)

The 23 chapter outlines name 70 distinct core papers. Of these, 64 introduce a method or algorithm. The topic guides add 5 more methods. The 69 entries below include quantization, adaptation, training and decoding algorithms. Papers whose primary contribution is a comparative study are listed separately. Each work counts once across chapters and publication versions.

Use the paper links in the tables to read the Markdown directly on GitHub. In the downloaded reader, choose **Core method walkthroughs**. The chapter names beside each entry refer to the two book outlines and the topic guides.

| Evidence | Papers | What the link establishes |
|---|---:|---|
| Implementation | 44 | Follows the method through a pinned implementation. Some commands have documented blockers. |
| Component | 6 | Traces the available part of the method. Remaining steps come from the manuscript. |
| Reproduction | 3 | Follows an independent implementation. Author equivalence remains open. |
| Related code | 9 | Checks specific operations in related software. The paper’s full method remains unverified. |
| Baseline only | 2 | Shows where the paper changes a verified comparator. Its own implementation remains unverified. |
| Paper only | 5 | Describes the main-body algorithm and states what could not be checked in source. |

Verification covers the cited source and the arithmetic described in each entry. No model runs or benchmark reproductions are implied. A repository entry can overlap the conference collection. Counts from the two directories cannot be added.

## Exact catalog filter

These 18 entries have both **Chapter → Section = Core papers** and **Paper metadata → Type = Method**. In the offline reader, choose **Core papers tagged Method**. The longer lists below also include algorithms from the book outlines and topic guides with other or missing metadata.

[OBC](../224-Optimal-Brain-Compression.md) (Implementation) · [ZeroQuant](../179-ZeroQuant.md) (Component) · [LLM.int8()](../085-LLM-int8.md) (Implementation) · [SmoothQuant](../155-SmoothQuant.md) (Component) · [QuIP](../059-QuIP.md) (Implementation) · [QuaRot](../058-QuaRot.md) (Implementation) · [SpinQuant](../192-SpinQuant.md) (Component) · [AQLM](../006-AQLM.md) (Implementation) · [QuIP#](../057-QuIP-sharp.md) (Implementation) · [SpQR](../128-SpQR.md) (Implementation) · [BiLLM](../111-BiLLM.md) (Implementation) · [PT²-LLM](../135-PT2-LLM.md) (Implementation) · [SageAttention](../319-SageAttention.md) (Implementation) · [KVQuant](../091-KVQuant.md) (Implementation) · [KIVI](../258-KIVI.md) (Implementation) · [MC-MoE](../201-MC-MoE.md) (Implementation) · [MoEQuant](../175-MoEQuant.md) (Implementation) · [CurveTQ](2610.09212.md) (Baseline only)

## Post-training quantization

| Paper | Chapters | Evidence | What to check |
|---|---|---|---|
| [AdaRound](2004.10568.md) | I.1, I.4, reconstruction, weights | Related code | Later Qualcomm AIMET PyTorch AdaRound example at W8. Soft folding followed by frozen-grid simulation. Original W4 experiment unverified. |
| [OBC](../224-Optimal-Brain-Compression.md) | I.1, weights | Implementation | An exact zero winner suppresses the outlier override. A single reference-model batch supplies the activation ranges after the weight pass. |
| [GPTQ](2210.17323.md) | I.1, I.3, calibration, weights | Implementation | README W4 LLaMA path evaluates decoded dense weights. Optional three-bit packer lacks grouped grids and cannot encode W4. |
| [AWQ](2306.00978.md) | I.1, weights | Implementation | W4 G128 Llama example. Packed dump rewrites the filename with -v2, while README reload uses the old name. |
| [ZeroQuant](../179-ZeroQuant.md) | I.2, I.4, activations, reconstruction | Component | The compression package reports removal. Surviving components cover grouped weight reconstruction and a separate QKV binding. The full W8A8 pipeline remains unverified. |
| [LLM.int8()](../085-LLM-int8.md) | I.2, activations | Implementation | The CUDA path includes magnitudes equal to six. A smaller value in another row of a flagged column can set that row’s scale before the column is cleared. |
| [SmoothQuant](../155-SmoothQuant.md) | I.2, activations | Component | OPT collects channel maxima before smoothing and scalar ranges after smoothing. The static INT8 export and simulated evaluator make different choices. |
| [Self-calibration](2410.17170.md) | I.3, calibration | Paper only | Only README.md title. Public branch and pinned tree checked. Manuscript generator and compressor settings only. |
| [BRECQ](2102.05426.md) | I.4, II.2, reconstruction | Implementation | ResNet-18 single-GPU W2A4. MSE branch, no Fisher weights. Separate activation pass changes prefix and exponent. |
| [ZeroQuant-V2](2303.08302.md) | I.5, compensation | Related code | DeepSpeed cites the paper and has an asymmetric quantizer, but LoRC fitting and inference were not found. Low-rank method is paper-only. |
| [LoftQ](../196-LoftQ.md) | I.5, II.7, compensation | Implementation | The GLUE path alternates fake quantization and residual SVD. Adapter initialization for GSM8K and the final task checkpoint enter through different paths. |
| [QERA](../../preview-eight-new-prompt/QERA.md) | I.5, II.7, compensation | Implementation | The fitted error uses a weighted residual. Inference must account for the inverse scaling, factor precision and singular-scale fallback. |
| [QuIP](../059-QuIP.md) | I.6, rotations | Implementation | The triangular sweep runs in reverse order. The basis of the reported proxy error deserves a separate check after undoing the transform. |
| [SliceGPT](2401.15024.md) | I.6, rotations | Implementation | Phi-2 parallel route. Default random retained orientation, pre-normalization PCA samples and full-width final head. Static trace only. |
| [QuaRot](../058-QuaRot.md) | I.6, rotations | Implementation | The packed GPTQ list looks up `self_attn.v_proj=` with a trailing equals sign. Packed prefill attends to pre-cache K/V while decoding reads the cache. |
| [SpinQuant](../192-SpinQuant.md) | I.6, rotations | Component | The GPTQ example fits rotations with 16-bit weights. The launcher uses cosine decay and the optimizer caps each step before five fixed-point iterations. |
| [AQLM](../006-AQLM.md) | I.7, vectors | Implementation | Beam scoring retains contributions from outside the current group. The next block consumes the updated inputs, clarifying a changed assignment between paper versions. |
| [QuIP#](../057-QuIP-sharp.md) | I.7, vectors | Implementation | The default performs ten refinements after LDLQ. The last group is treated differently by the tuning schedule. |
| [GPTVQ](2402.15319.md) | I.7, vectors | Implementation | 2D weighted route uses triangular diagonal for initial clustering and reciprocal at assignment. Dense checkpoint output. Packed mobile execution unverified. |
| [HAWQ-V2](1911.03852.md) | I.8, mixed-precision | Related code | Author notebook supplies fixed normalized trace arrays and related 4/8-bit ILP. Static configuration matched independent enumeration. No V2 estimator or Pareto sweep established. |
| [OWQ](2306.02272.md) | I.8, mixed-precision | Implementation | LLaMA-7B nominal 3.01. Protected columns absorb corrections. Verified storage arithmetic and harness dispatch statically. No weak column fine-tuning run. |
| [SpQR](../128-SpQR.md) | I.8, mixed-precision | Implementation | The packed decoder adds exceptions to the dense result. A fractional zero point can make the dense code for zero contribute a residual at a replaced weight. |
| [SqueezeLLM](../119-SqueezeLLM.md) | I.8, mixed-precision | Implementation | The sparse packer subtracts the centroid before storing an exception. The example’s magnitude budget differs from the paper’s, and the sensitivity producer is external. |
| [PB-LLM](../099-PB-LLM.md) | I.9, binary | Implementation | The sign of the compensation in the code differs from Eq. 5. PTQ fits zero-filled groups per output row, while QAT pools ordinary weights across the matrix. |
| [BiLLM](../111-BiLLM.md) | I.9, binary | Implementation | The second sign fit uses the residual after the first fit. The mask determines which values enter the row mean and mean absolute deviation at each order. |
| [PT²-LLM](../135-PT2-LLM.md) | I.9, binary | Implementation | Column selection averages normalized directions, bypasses down projections, and runs before the final ternary calibration against the input Gram matrix. |
| [PTQ4ViT](2111.12293.md) | I.10, attention | Implementation | Batching simulation. Probability grids are added. The script does not deploy the integer representation. |
| [FQ-ViT](2111.13824.md) | I.10, attention | Implementation | Extrema over the calibration stream, PTF losses on final batch. Simulation restores floating values before the value product. |
| [Softmax bias correction](2309.01729.md) | I.10, attention | Paper only | Paper names AIMET. A paper-specific calibration and offset-folding implementation could not be verified. |
| [SageAttention](../319-SageAttention.md) | I.10, attention | Implementation | GPU dispatch changes the accumulators. Restoring the key-centering shift matters for the returned log-normalizer. |
| [KVQuant](../091-KVQuant.md) | I.11, cache | Implementation | The four-bit Llama fit uses the raw squared gradients, omitting the squared half-range factor in Appendix E. The sparse tail has separate fixed-capacity storage. |
| [KIVI](../258-KIVI.md) | I.11, cache | Implementation | The query scores a full residual before packing it. With grouped query heads the dense-only value branch omits the repetition used in the mixed branch. |
| [GEAR](2403.05527.md) | I.11, cache | Implementation | Simulation and packed GEAR-L differ. Ungrouped default omits prefill flag. Packed launch and exact-block boundaries unverified. |
| [QJL](2406.03482.md) | I.11, cache | Implementation | Static Llama 2 trace. CLI lacks config_dir. Short prompt handling and multi-device placement unverified. |
| [QMoE](2310.16795.md) | I.12, experts | Implementation | Ternary Switch save and Sub1Linear reload. No numerical or kernel execution. |
| [QuantMoE-Bench](2406.08155.md) | I.12, experts | Component | Both proposed scorers and mixed GPTQ are present. The Mixtral CLI exposes evaluation and hard-coded allocations. Score conversion and the DeepSeek predictor selections were not recovered. Mixed packing can omit two-bit layers when the four-bit class is ExLlama v1. |
| [MC-MoE](../201-MC-MoE.md) | I.12, experts | Implementation | All 32 supplied layers use their 20-bit allocation. At one to three bits GPTQ skips within-block compensation. Single-token decoding bypasses protection. |
| [MoEQuant](../175-MoEQuant.md) | I.12, experts | Implementation | The Mixtral gate is rounded before its replay supplies expert weights. The published command also refers to a missing rotation helper and an absent calibration file. |
| [Quantization Meets Reasoning](2505.11574.md) | I.13, reasoning | Paper only | Step-level Silver Bullet data construction and adapter DPO constitute a new recovery method. No paper-specific executable release verified. Pair truncation, masks and adapter deployment remain open. |
| [Quantized Reasoning Models Think Longer](2606.00206.md) | I.13, reasoning | Related code | Independent GLM-5.2 vLLM adaptation. 43 default IDs and λ = 5 differ from 50 curated markers and the 0.5–4.0 sweep. Author code, tokenizer mapping and runner behavior unverified. |

## Training and fine-tuning

| Paper | Chapters | Evidence | What to check |
|---|---|---|---|
| [Bengio et al. on the STE](1308.3432.md) | II.1 | Paper only | Author code not verified. Eq. (3) prints an inequality opposite to the probability convention used by the proof. |
| [PACT](1805.06085.md) | II.1 | Reproduction | Independent PyTorch reproduction. The outer weights use eight bits, the scalar gets both explicit L2 and optimizer decay, and checkpoint writes are inactive. Paper authors’ TensorFlow code unverified. |
| [LSQ](1902.08153.md) | II.1 | Reproduction | Independent LSQ-Net A2W3 recipe. Activation steps start at one, the symmetric grid omits −4, and boundary layers use identity maps. Author code and deployment unverified. |
| [QuEST](2502.05003.md) | II.1 | Implementation | Four-bit C4 training path. One-bit adjustment compared by inspection. Packed inference kernel and runtime untested. |
| [OmniQuant](../026-OmniQuant.md) | II.2 | Implementation | The optional extra target applies the teacher block to student-prefix inputs. It addresses a different discrepancy from the ordinary teacher trajectory. |
| [EfficientQAT](2407.11062.md) | II.2 | Implementation | Llama-2-7B W2G64 RedPajama scripts. Packing boundary and scale-only update traced statically. |
| [Q8BERT](1910.06188.md) | II.3 | Component | The remote BERT configuration host did not resolve. EMA layer behavior and export traced directly. MRPC layer settings are unverified. |
| [TernaryBERT](2009.12812.md) | II.3 | Implementation | MNLI TWN route. Symmetric activations and a different embedding scale on export. LAT and SQuAD are outside this trace. |
| [LLM-QAT](2305.17888.md) | II.3, II.5 | Implementation | Authors’ Hugging Face reproduction, separate from the internal training stack. Data filenames require alignment. No packed KV export verified. |
| [BinaryConnect](1511.00363.md) | II.4, II.9 | Implementation | Historical author implementation e14f47f with stochastic MNIST SGD. Different from current Lasagne port. No runtime or checkpoint reproduction. |
| [BitNet](2310.11453.md) | II.4 | Related code | Microsoft publishes a companion code listing. Executable comparison is independent kyegomez/BitNet. Original distributed trainer and packed inference unverified. |
| [BitNet b1.58](2402.17764.md) | II.4 | Component | Published training listing and later official I2_S conversion and CPU inference paths. Original end-to-end training and built kernel dispatch unverified. |
| [PV-Tuning](../065-PV-Tuning.md) | II.4 | Implementation | The trust rule includes the group crossing its threshold. The conversion example also lacks the switch needed to select the sharded checkpoint loader. |
| [Hinton et al. on distillation](1503.02531.md) | II.5 | Related code | No original trainer identified. Related PyTorch CIFAR-10 tutorial only. Specialist pipeline paper-only. |
| [BitDistiller](2402.10631.md) | II.5 | Implementation | The INT2 group-128 route estimates confidence from peak teacher probabilities and can divide eleven batch means by ten. AWQ and TinyChat kernel compatibility remains unverified. |
| [LoRA](2106.09685.md) | II.6 | Implementation | The GPT-2 example adapts query and value independently and disables automatic merging. Its last save can replace an adapter checkpoint with the full model. |
| [AlphaTuning](2210.03858.md) | II.6 | Related code | AnyBCQ exposes the greedy sign decomposition. The GPT-2 paper updates only the first coefficient per group. The original trainer remains unverified. |
| [QLoRA](../211-QLoRA.md) | II.6 | Implementation | Guanaco puts both sides of a conversation in the target. Checkpoint reload restores the adapter and starts a new optimizer and schedule. |
| [LQ-LoRA](../079-LQ-LoRA.md) | II.7 | Implementation | The generator enumerates 432 configurations against the paper’s 243. The reload conversion expects a legacy container and can reject the current quantizer’s default output. |
| [QA-LoRA](2309.14717.md) | II.8 | Implementation | The forward uses group means. The merge divides by 32 and requires zero parameters that can store fractional changes. |
| [L4Q](2402.04902.md) | II.8 | Reproduction | The third-party trainer selects optimizer parameters before activating QKV scales. Its four-bit initializer differs from Eq. 15 on a negative-dominated group. |
| [LR-QAT](2406.06385.md) | II.8 | Implementation | Four-bit weights keep four extra fractional bits during training. Fusion writes one signed byte per code and casts before clamping. |
| [QFT](2310.07147.md) | II.9 | Related code | The original Lion update agrees algebraically. QFT’s sparse weight split, integer stack and state writeback remain unverified. |
| [Direct quantized training](2412.04787.md) | II.9 | Implementation | Initialization uses the absolute mean. Each optimizer step then uses the old signed maximum, and stores grid values in the parameter’s original dtype. |

## Additional methods from the topic guides

| Paper | Chapters | Evidence | What to check |
|---|---|---|---|
| [CurveTQ](2610.09212.md) | research | Baseline only | QTIP supplies the baseline recurrence. CurveTQ moves curvature weights inside the branch cost and stores each free block start. Its own source remains unverified. |
| [Beyond Shadow Weights (QAR)](2609.21834.md) | research | Baseline only | The DQT source verifies the stochastic-rounding comparator. QAR agrees only under a fixed grid, SGD and a one-cell update. |
| [Owen-MoE](Hyo9CqELcu.md) | research | Paper only | No author code verified. The game changes availability and routing. Signed cancellation controls the ratio and the final two- or four-bit map. |
| [The Super Weight](0Ag8FQ5Rr3.md) | research | Related code | Independent OLMo-1B example, not an author release. Missing device argument blocks direct launch. Only one projection simulated with fixed z=3. No activation restoration, detection or author threshold fitting. |
| [Disaggregated Quantization](../292-Disaggregated-Quantization.md) | research | Implementation | The shared route selects activations before one projection. The split variant evaluates two projections for mixed batches and selects outputs. |

## Comparative studies

| Paper | Chapters | Evidence | What to check |
|---|---|---|---|
| [Williams & Aletras](https://arxiv.org/abs/2311.09755v2) | I.3, calibration | Study | Compares calibration sets for existing pruning and PTQ algorithms. |
| [Quantization Hurts Reasoning?](https://arxiv.org/abs/2504.04823) | I.13, reasoning | Study | Compares existing quantizers and reasoning behavior across precision settings. |
| [Evaluating Quantized LLMs](../164-Evaluating-Quantized-LLMs.md) | I.14, evaluation | Study | Evaluation framework. The earlier conference collection has a benchmark implementation trace. |
| [Quantization Strategies](https://arxiv.org/abs/2402.16775) | I.14, evaluation | Study | Comparative evaluation of quantization strategies and alignment. |
| [Accuracy Is Not All You Need](https://arxiv.org/abs/2407.09141) | I.14, evaluation | Study | Measures changes in individual predictions after compression. |
| [Multilingual LLMs](https://arxiv.org/abs/2407.03211) | I.14, evaluation | Study | Assesses language-dependent degradation from existing quantizers. |
| [When Quantization Helps](https://openreview.net/pdf?id=GYm4mg9yGQ) | research | Study | Studies correction mechanisms in already quantized models through controlled interventions. |
