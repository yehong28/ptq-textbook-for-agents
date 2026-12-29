# Quantization methods in released code

The [core method directory](core/README.md) covers both books and the topic guides. It links back to the entries below when a paper belongs to both collections. The inventory and counts on this page refer to the conference collection.

[Open the searchable paper index](../../paper-index.html) · [All 350 papers](inventory.tsv) · [Coverage and gaps](#how-much-has-been-checked) · [Independent checks](#independent-numerical-checks)

In the paper index, select **More filters → Write-up kind → Method walkthrough** to read the complete comparisons, including formulas and verbatim source lines. Select **Repository reading** for the shorter notes. A search such as `code_selection_temperature` finds the launcher and optimizer in the same entry. The Markdown files below also open independently.

**Reading order.** Papers with local implementation code come first, in inventory order. Each walkthrough starts from a specific command or configuration, identifies the tensors being changed and follows the result into storage, reload or inference as far as that release allows. A comparison can expose an incomplete release or a broken command. Source inspection does not establish that the program runs or that a reported result is reproducible.

**208 papers across 204 repositories** have detailed walkthroughs. Of the other 142 inventory entries, eight have only documentation, six have named sources without a local copy and 128 have no confirmed match.

**Jump to a batch**  [1–2](#batches-1-and-2) · [3–4](#batches-3-and-4) · [5–6](#batches-5-and-6) · [7](#batch-7) · [8](#batch-8) · [9](#batch-9) · [10](#batch-10) · [11](#batch-11) · [12](#batch-12) · [13](#batch-13) · [14](#batch-14) · [15](#batch-15) · [16](#batch-16) · [17](#batch-17) · [18](#batch-18) · [19](#batch-19) · [20](#batch-20) · [21](#batch-21) · [22](#batch-22)

## Batches 1 and 2

| Row | Walkthrough | What changes the interpretation |
|---|---|---|
| 001 | [BoA](001-BoA.md) | Rounding one head-row changes the remaining rows through both curvature factors. The parser also replaces the requested dead-direction constant by the reciprocal sequence length. |
| 002 | [LQER](002-LQER.md) | The hook averages a pair of sequences before taking a maximum. Which sequences are paired can change the scale and the low-rank approximation. |
| 003 | [ProjQ](003-ProjQ.md) | Without permutation, feedback into later columns can survive across solves. The projected curvature also depends on which calibration batch the helper retained. |
| 006 | [AQLM](006-AQLM.md) | Beam scoring retains contributions from outside the current group. The next block consumes the updated inputs, clarifying a changed assignment between paper versions. |
| 007 | [Drop-by-Drop](007-Drop-by-Drop.md) | The rotated moment keeps diagonal blocks only. The `35W` preset supervises prefixes of length three and five even though four levels can be read. |
| 008 | [AlphaPruning](008-AlphaPruning.md) | The spectral estimate is cached. Parameter counts enter when mapping layer scores to the overall pruning fraction. |
| 009 | [WaterSIC](009-WaterSIC.md) | The solve uses separate row and column scales. A residual-branch cross term can change the target when the compressed prefix has changed the input. |
| 010 | [ARB-LLM](010-ARB-LLM.md) | The single-term update fits the new scale with the previous signs, then recomputes the signs. |
| 012 | [OWL](012-OWL.md) | The threshold comes from pooled projections. The allocation centers fractions over blocks, so the parameter-weighted budget needs a separate check. |
| 013 | [GPTAQ](../preview-eight-new-prompt/GPTAQ.md) | Pairing the wrong cached teacher batch with a student batch changes the cross moment and hence the weight correction. |
| 014 | [aespa](014-aespa.md) | The output metric is split by head. A common input covariance alone cannot reconstruct the value update. |
| 015 | [Zero Sum SVD](015-ZS-SVD.md) | The rank planner uses the sign of the accumulated predicted loss change to choose which queue to consult next. |
| 018 | [DistriQuant](018-DistriQuant.md) | With 20 ranked candidates the default prefix loop tries sizes 1 through 19. A different search over independent swaps would cover different masks. |
| 019 | [Microscaling](019-Microscaling.md) | Rounding the block scale in mode 143 can shift even the decoded maximum. |
| 021 | [BOF4](021-BOF4.md) | A negative absolute extremum becomes positive one during normalization. The stored scale restores the sign. |
| 022 | [RCO](022-RCO.md) | The cost projection acts on the gradient before Adam. The finite optimizer step can still change expected cost. |
| 023 | [QLLM](../preview-eight-new-prompt/QLLM.md) | The merge candidates exclude channels reserved for splitting. Merging first makes room for their copies. |
| 024 | [Weight averaging for PTQ](024-Weight-averaging-for-PTQ.md) | Age is measured in snapshot intervals. A positive lag penalty can completely remove older checkpoints. |
| 026 | [OmniQuant](026-OmniQuant.md) | The optional extra target applies the teacher block to student-prefix inputs. It addresses a different discrepancy from the ordinary teacher trajectory. |
| 027 | [ResComp](027-ResComp.md) | Width changes which operand enters delayed compensation. The checkout also lacks imports needed by the documented path. |
| 028 | [PQQP](028-PQQP.md) | The order switch determines which model supplies calibration inputs and which weights are eligible for subsequent pruning. |
| 029 | [Sparsity and quantization](029-Sparsity-and-quantization.md) | The Llama 3 example selects unstructured pruning first, even with N and M set to 2 and 4. |
| 030 | [QEP](030-QEP.md) | The GPTQ path separates regularization of the inverse from propagation of inherited error. The AWQ hook uses matched inputs from two prefixes. |
| 031 | [Decomper](031-Decomper.md) | The OPT script imports a helper under a missing name and reads differently named teacher files. The Llama loss couples several depths. |

## Batches 3 and 4

| Row | Walkthrough | What changes the interpretation |
|---|---|---|
| 036 | [LiftQuant](036-LiftQuant.md) | The ordinary 20-to-8 search enumerates a sign codebook. The fast search requires a separate flag. Two ambiguous option names affect the example. |
| 037 | [INT vs. FP](037-INT-vs-FP.md) | The comparison uses a top-25 KL reduction. The backward path passes `bits` to a helper whose parameter is `bit`. |
| 038 | [NSNQuant](038-NSNQuant.md) | Four-bit normalization statistics are decoded before each dependent transformation. Packed generation and the perplexity path consume different representations. |
| 039 | [Rotated Runtime Smooth](039-Rotated-Runtime-Smooth.md) | The simulation skips runtime smoothing on Q, K and V. In the KV4 example the V path is ungrouped. |
| 040 | [DP-LLM](040-DP-LLM.md) | The switch between neighboring precisions comes from a distribution of output differences. Single-vector decoding uses a separate lookup path. |
| 041 | [PeRQ](041-PeRQ.md) | MassDiff uses one sequence for its ranking. The trainer's 100 steps and Appendix B's 100 epochs imply different update budgets. |
| 042 | [LinQuant](042-LinQuant.md) | In the Mamba-2 path the state read can use an INT8 snapshot while the recurrent carry stays in FP32. |
| 043 | [PuzzleMoE](043-PuzzleMoE.md) | Routing ranks logical experts first. The fused projections then unpack a shared magnitude and separate expert information per tile. |
| 048 | [Q-Palette](048-Q-Palette.md) | In the optional variant search the latency lookup compares a string with integer one. Both variants use the same false branch. |
| 049 | [FPTQuant](049-FPTQuant.md) | The example disables the fused kernel. The ordinary `jsd` path averages both directions of KL without a mixture, and calibration drops the batch cap. |
| 051 | [GEMQ](051-GEMQ.md) | Mixtral's `c2c3` constraints require one expert at each of two top widths per layer. The shipped script skips router tuning. |
| 053 | [Quartet](053-Quartet.md) | Gradient rounding is stochastic in the training recipe. The scaling notebook labels a BF16 series as FP8. |
| 054 | [GLVQ](054-GLVQ.md) | The public reimplementation searches E8P codes with a learned generator. Diagnostic arrays for two local sweeps do not imply two extra assignment passes. |
| 056 | [GuidedQuant](056-GuidedQuant.md) | Three configured scalar iterations give two complete alternating cycles. The unguided flag changes file paths on a fresh run. |
| 057 | [QuIP#](057-QuIP-sharp.md) | The default performs ten refinements after LDLQ. The last group is treated differently by the tuning schedule. |
| 058 | [QuaRot](058-QuaRot.md) | The packed GPTQ list looks up `self_attn.v_proj=` with a trailing equals sign. Packed prefill attends to pre-cache K/V while decoding reads the cache. |
| 059 | [QuIP](059-QuIP.md) | The triangular sweep runs in reverse order. The basis of the reported proxy error deserves a separate check after undoing the transform. |
| 062 | [SparseGPT](062-SparseGPT.md) | Inclusive thresholding and per-row 2:4 selection treat ties differently. A dense matrix with zeros can still be the saved representation. |
| 064 | [OBR](064-OBR.md) | The GPTQ suffix begins at 50% independently of `--obr_alpha` on the traced path. The sign of the correction follows the definition of the perturbation. |

## Batches 5 and 6

| Row | Walkthrough | What changes the interpretation |
|---|---|---|
| 065 | [PV-Tuning](065-PV-Tuning.md) | The trust rule includes the group crossing its threshold. The conversion example also lacks the switch needed to select the sharded checkpoint loader. |
| 068 | [GANQ](068-GANQ.md) | The OPT solver fits with an offset Gram matrix and scores against the repaired matrix before the offset. It retains the best whole iterate. |
| 069 | [FlatQuant](069-FlatQuant.md) | Calibration feeds reference outputs to the next layer. Simulated prefill reads rounded K/V, whereas the packed path writes the cache and attends to the original K/V on that call. |
| 070 | [LC-PTQ and LC-QAT](070-LC-PTQ-and-LC-QAT.md) | The Qwen3-1.7B example selects the identity rotation. Its QAT path uses a scalar affine decoder where the paper gives a general matrix and vector. |
| 071 | [any4](071-any4.md) | The active path takes the magnitude of the mean activation, which allows opposite signs to cancel. The appendix and Eq. (23) differ here. |
| 072 | [AffineQuant](../preview-eight-new-prompt/AffineQuant.md) | The QKV mask widens across the input space while the output mask keeps heads separate. |
| 073 | [MirrorQuant](073-MirrorQuant.md) | The Llama-2-7B recipe trains the second rotation using an activation loss that omits the output projection in Eq. (15). The fourth rotation uses normalized tokens. |
| 075 | [LogART](075-LogART.md) | The OPT recipe needs `--scale_search` and `--round_weight` in place of the two flags in the README. Search assigns a grid to each output channel before learning the rounding decisions. |
| 076 | [STLA](076-STLA.md) | The README enables learned rounding and GPTAQ. The OPT script disables learning and uses GPTQ. |
| 078 | [NanoQuant](078-NanoQuant.md) | Fitting can leave signs fixed while scales change. The packed checkpoint encodes the sign bit with the opposite convention to Fig. 2. |
| 079 | [LQ-LoRA](079-LQ-LoRA.md) | The generator enumerates 432 configurations against the paper’s 243. The reload conversion expects a legacy container and can reject the current quantizer’s default output. |
| 080 | [QERA](../preview-eight-new-prompt/QERA.md) | The fitted error uses a weighted residual. Inference must account for the inverse scaling, factor precision and singular-scale fallback. |
| 081 | [SERQ](081-SERQ.md) | The simulated and packed MXFP4 scales can differ. The benchmark also initializes random weights separately from the fitted model. |
| 082 | [CALDERA](082-CALDERA.md) | The template fits the low-rank term first. The solver can retain intermediate solutions after individual updates, giving 39 eligible states in 20 passes. |
| 084 | [DepthQuant](084-DepthQuant.md) | The target-specific filter can break nesting across budgets. At depth two the solver holds the last block at its anchor. |
| 085 | [LLM.int8()](085-LLM-int8.md) | The CUDA path includes magnitudes equal to six. A smaller value in another row of a flagged column can set that row’s scale before the column is cleared. |
| 086 | [CodeQuant](086-CodeQuant.md) | The reassignment call supplies the same activation twice. Above the numerical floor, its diagonal correction reduces to nearest-centroid assignment. |
| 087 | [NeUQI](087-NeUQI.md) | Refining the winning spacing can cross the nominal search limit. Saving also changes the sign convention for the offset. |
| 088 | [Any-Precision LLM](../preview-eight-new-prompt/any-precision.md) | Assigning children indices `2c` and `2c+1` lets a shorter prefix recover their parent cluster. |
| 089 | [NestQuant](089-NestQuant.md) | QA-LDLQ is optional. The simulator keeps decoded bfloat16 weights and a floating-point cache. The scale-fitting script is missing. |
| 091 | [KVQuant](091-KVQuant.md) | The four-bit Llama fit uses the raw squared gradients, omitting the squared half-range factor in Appendix E. The sparse tail has separate fixed-capacity storage. |
| 093 | [EntQuant](093-EntQuant.md) | With Float8, optimization penalizes four times the mean absolute symbol. Byte entropy is measured separately. Loading a saved model compresses the symbols again. |
| 095 | [NuBitQ-OCP](095-NuBitQ-OCP.md) | A local definition shadows the dataset loader. In the compensation branch, the scorer adds the selected quantization error and the installed weight subtracts it. |

## Batch 7

| Row | Walkthrough | What changes the interpretation |
|---|---|---|
| 097 | [Minimising Outlier Features](097-Minimising-Outlier-Features.md) | The logger centers each token, normalizes by a global RMS and records the sample variance of channel energies. Adding one cannot undo the centering. |
| 098 | [YAQA](098-YAQA.md) | Sketch B keeps cross-token terms within each sequence. The collector overrides its FP64 option. The default table width fails the codebook constructor’s assertion. |
| 099 | [PB-LLM](099-PB-LLM.md) | The sign of the compensation in the code differs from Eq. 5. PTQ fits zero-filled groups per output row, while QAT pools ordinary weights across the matrix. |
| 103 | [FrameQuant](103-FrameQuant.md) | The packing step changes the rotation seeds, drops the output frame and rounds again. The dense evaluation precedes this step. |
| 105 | [PrismQuant](105-PrismQuant.md) | The Qwen path keeps floating-point cache entries for query-dependent corrections. Its reference quantizer and the separate Triton packer can disagree on ties. |
| 108 | [MagR](108-MagR.md) | Only the final calibration window reaches the proximal step. GPTQ and coordinate descent still use all samples. |
| 109 | [ResQ](109-ResQ.md) | The Llama-3.2-1B evaluation sets `--w_bits 16`, bypassing the paper’s mixed-weight GPTQ step. It simulates mixed precision for activations, keys and values. |
| 110 | [Preserve-Then-Quantize](110-Preserve-Then-Quantize.md) | The rank selector uses a square noise probe even for rectangular weights. After preserving a subspace and rounding, the PTQ recipe refits all correction directions. |
| 111 | [BiLLM](111-BiLLM.md) | The second sign fit uses the residual after the first fit. The mask determines which values enter the row mean and mean absolute deviation at each order. |

## Batch 8

| Row | Walkthrough | What changes the interpretation |
|---|---|---|
| 114 | [DartQuant](114-DartQuant.md) | The collector sees 128 sequences, but R1 trains on the same ten sampled IDs each epoch. The default R2 loop never reaches its gradient accumulation boundary. |
| 115 | [DuQuant](115-DuQuant.md) | The transform search averages calibration sequences before choosing a rotation. The greedy step uses a row index modulo the block size to choose a feature. |
| 116 | [DuoGPT](116-DuoGPT.md) | The script scales the input correction by 0.125. With distinct scores, an inclusive cutoff removes one additional weight per tile. |
| 117 | [SliM-LLM](117-SliM-LLM.md) | The bit search omits the endpoints and scores a reverse KL divergence. The CUDA representation gives nominally binary weights two-bit slots. |
| 119 | [SqueezeLLM](119-SqueezeLLM.md) | The sparse packer subtracts the centroid before storing an exception. The example’s magnitude budget differs from the paper’s, and the sensitivity producer is external. |
| 123 | [GlowQ](123-GlowQ.md) | The selective runner ranks groups by the sum of retained singular values and scores every prefix on the test split. It never selects a validation winner. |
| 124 | [UniSVQ](124-UniSVQ.md) | The identity grid is fixed. The example refines assignments and tunes the input and output scales on teacher states for one epoch. |
| 125 | [SINQ](125-SINQ.md) | The CLI suffix changes dispatch for the activation-aware recipe. A conditional fallback can retain an NF4 label after encoding uniform integers. |
| 126 | [SliderQuant](126-SliderQuant.md) | The W2A16 schedule makes 21 visits to windows on 32 layers. Weights outside the rounded prefix still change the grid fitted to that prefix. |
| 127 | [Soft Prompt Recovery](127-Soft-Prompt-Recovery.md) | Validation includes zero losses at ignored prompt positions in the mean. Extending the prompt can lower the logged perplexity even with unchanged text-token losses. |
| 128 | [SpQR](128-SpQR.md) | The packed decoder adds exceptions to the dense result. A fractional zero point can make the dense code for zero contribute a residual at a replaced weight. |

## Batch 9

| Row | Walkthrough | What changes the interpretation |
|---|---|---|
| 130 | [STBLLM](130-STBLLM.md) | The example varies the number pruned per eight across layers. Centering and later reconstruction can move previously zeroed positions away from zero. |
| 132 | [OutEffHop](132-OutEffHop.md) | OPT adds a unit term to the softmax denominator. The separate theory implementation uses ordinary softmax. |
| 133 | [Quantizable Transformers](133-Quantizable-Transformers.md) | The BERT validator calibrates on evaluation batches and leaves both the gate network and the language-model head in floating point. |
| 135 | [PT²-LLM](135-PT2-LLM.md) | Column selection averages normalized directions, bypasses down projections, and runs before the final ternary calibration against the input Gram matrix. |
| 136 | [TWLA](136-TWLA.md) | The activation search uses test data and halves the interaction cost between neighboring layers by default. The linear weight state is dense. |
| 138 | [QTIP](138-QTIP.md) | The two-bit recipe packs 512 bits per 256 weights. The requested lookup-table training in distillation lacks a gradient path through the shown decoder. |
| 140 | [TileQ](140-TileQ.md) | The launcher leaves a row variable unset. A 1,408-wide down projection also conflicts with the default 256-wide Walsh transform. |
| 141 | [2PTC](141-2PTC.md) | The first pass records pre-rounding weights for a new grid. The second starts from the original input. The optional selector compares damped losses. |
| 142 | [DLP](142-DLP.md) | The recomputation branch takes a mean despite the median setting. Centering the rates fixes their average while allowing values below the nominal minimum. |
| 143 | [HBLLM](143-HBLLM.md) | The column norm acts on squared weights divided by squared factor diagonals. The chosen prefix minimizes a proxy error before Haar fitting. |
| 144 | [GPTQ-Babai](144-GPTQ-Babai.md) | The SSQR checkpoint holds a dense correction array until conversion. HPTQ measures Huffman code lengths but saves int16 symbols. |

## Batch 10

| Row | Walkthrough | What changes the interpretation |
|---|---|---|
| 147 | [AdaDim](147-AdaDim.md) | The output path controls adaptive search. For two projections a hook drops the batch dimension and the reference from the first sequence is broadcast. |
| 148 | [WUSH](148-WUSH.md) | The eigendecomposition recovers the SVD-based transform. The loader assumes the FP4 keys and their scales are in the same shard. |
| 149 | [LATMiX](149-LATMiX.md) | The active regularizer pulls each diagonal magnitude toward one. This is a stronger constraint than controlling only the determinant. |
| 150 | [LLM-Pruner](150-LLM-Pruner.md) | The recipe uses ten 64-token windows to score channels. The first-order pruning step and the rank-eight LoRA adapter have separate checkpoints. |
| 151 | [Attn-QAT](151-Attn-QAT.md) | The Blackwell forward code rounds attention probabilities. The supplied backward does not show the paper’s probability recomputation or second output. |
| 152 | [BitDelta](152-BitDelta.md) | An exact zero change gets a positive sign. Parameters outside the replaced projections can also change during distillation and enter the saved file. |
| 154 | [Microscaling FP4](154-Microscaling-FP4.md) | The example’s W4A16 default conflicts with its export request. In the GPTQ branch fixed grids follow the activation permutation, and the NVFP4 clipping search uses power 2.4. |
| 155 | [SmoothQuant](155-SmoothQuant.md) | OPT collects channel maxima before smoothing and scalar ranges after smoothing. The static INT8 export and simulated evaluator make different choices. |
| 156 | [LEMS + KFAC-SVD](156-LEMS-KFAC-SVD.md) | The pinned source transposes the output factor in whitening. Candidate evaluation uses dense products, while the installed model uses two factors. |
| 157 | [RWKVQuant](157-RWKVQuant.md) | The projection path selects by peak magnitude over RMS. The multiplier calibration drops its first batch when the second arrives. |
| 158 | [CodeGEMM](158-CodeGEMM.md) | The lookup kernel builds a 4,096-byte table for the example. Two simultaneous single-token requests instead materialize the dense weight matrix. |
| 159 | [PuDDing](159-PuDDing.md) | Router targets are log probabilities. Their maximum matches the paper’s loss minimum. Two bundled winner IDs disagree with the score vectors, which are the actual targets. |
| 160 | [Junk DNA Hypothesis](160-Junk-DNA-Hypothesis.md) | The N:M option counts removed entries. The last training step can skip both projection rules for excluded weights before evaluation and saving. |

## Batch 11

| Row | Walkthrough | What changes the interpretation |
|---|---|---|
| 161 | [ParetoQ](161-ParetoQ.md) | The launcher fixes training at four bits. The ternary selector uses zero, and the evaluation recipe points at a different binary checkpoint. |
| 162 | [Týr-the-Pruner](162-Tyr-the-Pruner.md) | The weighted mixture is commented out and the active path resets expected sparsity to zero. The final evaluation can use the last candidate instead of the saved winner. |
| 163 | [LLMCBench](163-LLMCBench.md) | The seven scripts supply individual measures. Cross-track aggregation, compression profiling and three deployment-library runs remain unverified. |
| 164 | [Evaluating Quantized LLMs](164-Evaluating-Quantized-LLMs.md) | The joint weight and activation path uses an affine grid per token. Cache quantization occurs after RoPE and before insertion. |
| 167 | [FlashLoop](167-FlashLoop.md) | The optimized third pass mutates the second hidden state in place. The fourth pass can compare two aliases of the same tensor, tying all finite scores. |
| 170 | [Ex Uno Pluria](170-Ex-Uno-Pluria.md) | LPE-BSR uses normalized grid coordinates, sample-indexed keys and a fresh floating-point parameter tree on each pass. The runner covers CLIP models. |
| 171 | [Scissorhands](171-Scissorhands.md) | The C4 runner uses the budget to size batches. The prompt routine masks attention scores while leaving the key and value tensors at full length. |
| 175 | [MoEQuant](175-MoEQuant.md) | The Mixtral gate is rounded before its replay supplies expert weights. The published command also refers to a missing rotation helper and an absent calibration file. |
| 176 | [FP8 exponent study](176-FP8-exponent-study.md) | Solving the maximum-value equation gives the plus sign used in the code. The printed inverse relationship has a minus sign. Batch normalization uses a separate calibration pass. |

## Batch 12

| Row | Walkthrough | What changes the interpretation |
|---|---|---|
| 177 | [Outlier Suppression](177-Outlier-Suppression.md) | CoLA measures weight ranges after gamma migration and disables weight rounding during both activation stages. The replacement normalization omits the source epsilon. |
| 179 | [ZeroQuant](179-ZeroQuant.md) | The compression package reports removal. Surviving components cover grouped weight reconstruction and a separate QKV binding. The full W8A8 pipeline remains unverified. |
| 180 | [LeanQuant](180-LeanQuant.md) | The clustering metric uses the inverse Cholesky factor. Two- and three-bit codes still use four-bit slots, and the CuPy path rebuilds dense weights. |
| 181 | [IR-QLoRA](181-IR-QLoRA.md) | Calibration tries 201 candidates. The evaluation command rebuilds the base using 251. The connection repeats coordinates in contiguous runs. |
| 182 | [IM-Unpack](182-IM-Unpack.md) | The algebra check uses floating-point products and the CUDA profiler measures packing separately. A signed maximum can undercount digits for negative outliers. |
| 183 | [AutoQRA](183-AutoQRA.md) | The loader cannot find either importance key in the supplied JSON. The 4 GB proxy limit never binds with the example counts, and refinement uses the noisy proxy. |
| 185 | [SLiM](185-SLiM.md) | The launcher disables weight quantization and adapters. The full branch fits a residual SVD, subtracts the adapter and quantizes the sparse base again. |
| 186 | [JSQ](186-JSQ.md) | Smoothing overwrites maxima each sample. The next block sees sparse outputs before quantization. The command bypasses simulated annealing. |
| 187 | [LLM-KICK](187-LLM-KICK.md) | The unofficial reproduction exits before scoring GPTQ TriviaQA. A packed-weight example requests eight bits but names a two-bit checkpoint. |
| 189 | [AdaQuant](189-AdaQuant.md) | Two caller keywords are absent from the optimizer signature. The bias script changes the configuration but keeps the compression 0.13 checkpoint. |
| 190 | [CAT-Q](190-CAT-Q.md) | The Qwen3-4B config uses raw weights for the scale. Eq. 3 centers them first. The packed exporter refuses a retained group mean. |
| 191 | [FlexRound](191-FlexRound.md) | The inner loader uses two cached entries, the relaxation penalty is zero and the converter copies dense reconstructed weights. |
| 192 | [SpinQuant](192-SpinQuant.md) | The GPTQ example fits rotations with 16-bit weights. The launcher uses cosine decay and the optimizer caps each step before five fixed-point iterations. |

## Batch 13

| Row | Walkthrough | What changes the interpretation |
|---|---|---|
| 196 | [LoftQ](196-LoftQ.md) | The GLUE path alternates fake quantization and residual SVD. Adapter initialization for GSM8K and the final task checkpoint enter through different paths. |
| 197 | [UniQL](197-UniQL.md) | Training zeros a contiguous tail. The loader retains prefixes of both query and key halves and quantizes the output projection again. |
| 199 | [Quant-dLLM](199-Quant-dLLM.md) | MCS pairs one timestep with each sequence. The detector uses a two-sigma threshold and the order dictionary keeps only the last projection group. |
| 201 | [MC-MoE](201-MC-MoE.md) | All 32 supplied layers use their 20-bit allocation. At one to three bits GPTQ skips within-block compensation. Single-token decoding bypasses protection. |
| 202 | [Router norm and variance](202-Router-norm-and-variance.md) | Mixtral uses the variance of the largest-norm row. Switch maximizes variance. For eight experts at 1.75 bits, the allocations also differ from the paper. |
| 203 | [MicroMix](203-MicroMix.md) | This checkout sends the weights to a W4 routine. The README points to a separate ICLR branch. Its calibration command here lacks a matching flag and smoothing output. |
| 204 | [MxMoE](204-MxMoE.md) | The solver ties gate and up. The generator expects a different schema, and the grouped benchmark takes the gate precision for shared-expert down. |
| 207 | [NestedFP](207-NestedFP.md) | The loader uses 1.8192 where the paper uses 1.75. The split caps the largest E4M3 field. The load-dependent switch is commented out. |

## Batch 14

| Row | Walkthrough | What changes the interpretation |
|---|---|---|
| 209 | [MatGPTQ](../preview-eight-new-prompt/MatGPTQ.md) | Reconstructing a prefix adds the interval midpoint after clearing discarded bits. |
| 211 | [QLoRA](211-QLoRA.md) | Guanaco puts both sides of a conversation in the target. Checkpoint reload restores the adapter and starts a new optimizer and schedule. |
| 216 | [E-PMQ](216-E-PMQ.md) | The shell selects groups of 32 and anchor strength one. Its 256 calibration entries repeat twelve prompts on the same batches for every expert. |
| 218 | [S-Quant](218-S-Quant.md) | The threshold test precedes coefficient rounding. A 16-basis maximum needs five count bits per block. The exported inference model is dense. |
| 220 | [AnyBCQ](220-AnyBCQ.md) | Intermediate widths use upstream activations from the highest precision. The single-vector kernel reads the selected sign planes and larger inputs trigger dense reconstruction. |
| 222 | [OSTQuant](222-OSTQuant.md) | Weight rounding stays off while fitting transforms. The output projection switches the scaling axis at merge. |
| 224 | [Optimal Brain Compression](224-Optimal-Brain-Compression.md) | An exact zero winner suppresses the outlier override. A single reference-model batch supplies the activation ranges after the weight pass. |

## Batch 15

| Row | Walkthrough | What changes the interpretation |
|---|---|---|
| 227 | [SageAttention2](227-SageAttention2.md) | Hopper selects the INT8 variant and skips query centering. The INT4 helpers have no reachable launch through the traced dispatcher. Ada takes the 2++ route. |
| 228 | [MoESQ](../preview-eight-new-prompt/MoESQ.md) | A mixture of legal masks can temporarily give a dense support during learning. |
| 229 | [SpikeLLM](229-SpikeLLM.md) | The four-step W4A4 recipe raises selected linear inputs to six bits and selected keys and values to five. The cache update precedes operand rounding. |
| 230 | [Quamba2](230-Quamba2.md) | The second clustering step slices original-order profiles using boundaries from sorted labels. Decode reads a floating update and stores a rounded state. |
| 231 | [Quamba](231-Quamba.md) | The Mamba1 observer uses a 99.95 percentile. The prompt scan keeps a floating prefix while decoding reads the rounded state on each step. |
| 232 | [SSDi8](232-SSDi8.md) | The recurrence carries wider register state than the signed bytes stored in memory. The within-chunk output still uses an FP16 product. |
| 234 | [SealKV](234-SealKV.md) | The CUDA serving loop seals one row per step and attention consumes the middle in increments of 32. K2V2 needs both width overrides. |
| 235 | [BPDQ](235-BPDQ.md) | Each refinement restarts from the same incoming columns. One iteration wins for the group before coefficients narrow to the module dtype. Triton consumes the packed planes. |
| 237 | [SAGE](237-SAGE.md) | Fitting tempers second moments. Split selection uses raw moments after rounding the offset and step to FP16. The example exports dense weights. |
| 239 | [ADE](239-ADE.md) | The rank probe may fall between whole groups. Adaptation materializes dequantized factors, and serving dispatch counts every flattened input row. |

## Batch 16

| Row | Walkthrough | What changes the interpretation |
|---|---|---|
| 241 | [CommVQ](241-CommVQ.md) | The key fitter runs 21 residual stages. Triton keeps 12-bit joint indices in int16 and a live breakpoint interrupts a 128-token flush. |
| 244 | [ChanMix](244-ChanMix.md) | The saved Llama plan promotes the 76 smallest grouped maxima out of 256 heads. The release lacks score generation. |
| 245 | [LRQK + KVQuant](245-LRQK-KVQuant.md) | The combined path restores pre-RoPE KVQuant to half tensors. Rank-32 LRQK factors drive selection and a pairwise comparison detects hits. |
| 247 | [BellowsKV](247-BellowsKV.md) | BellowsKV-A fits separate complex maps per rotary frequency, packs four-bit residuals and flushes every 128 tokens. The paper’s eviction rule is missing from that path. |
| 249 | [CAPKV](249-CAPKV.md) | The released score uses one solve with a future rotary anchor. Top-k gathering lives in KVPress and the diagnostic log determinant adds the identity twice. |
| 250 | [PatternKV](250-PatternKV.md) | Prefill selects by squared distance and decode by residual span. A prompt of exactly 128 tokens can overshoot the value flush trigger. |
| 252 | [μ-Zero](252-mu-Zero.md) | The four-bit path fixes alpha at two. A grouped prefix leaves 128 to 191 positions dense, and the combined kernel is optional. |
| 253 | [SCBench](253-SCBench.md) | KIVI keeps its initial compressed prefix and extends dense tails. Multi-turn prompts include reference answers while multi-request prompts share a prefix. |
| 254 | [SALE](254-SALE.md) | The CUDA threshold adds the maximum outside the logarithm, matching the inequality before Eq. 3. Calibration and Sage INT8 evaluation use different products. |
| 255 | [Palu](255-Palu.md) | Default rank allocation averages RMS gradients per projection. The evaluator disables caching, while a separate FP16 path stores latents and fuses value reconstruction. |
| 256 | [STAR-KV](256-STAR-KV.md) | The nominal mixed grid uses 3.2 bits. The MHA decoder stores every channel in four bits, with additional bfloat16 scales. |

## Batch 17

| Row | Walkthrough | What changes the interpretation |
|---|---|---|
| 258 | [KIVI](258-KIVI.md) | The query scores a full residual before packing it. With grouped query heads the dense-only value branch omits the repetition used in the mixed branch. |
| 259 | [PolarQuant](259-PolarQuant.md) | The scripts select ordinary auto models. The polar class wraps negative angles, subtracts separate minima and factors the lookup into two tables. |
| 260 | [AQUA-KV](../preview-eight-new-prompt/aquakv.md) | The value predictor consumes the reconstructed key. A cache write and a subsequent read can use different precision. |
| 261 | [PrefixKV](261-PrefixKV.md) | The CLI ratio controls removals. The supplied 7B file retains 16,028 of 32,000 hypothetical entries after layer-wise rounding. |
| 262 | [KVzip](262-KVzip.md) | The global mask excludes the boundary score and all ties. Uniform pruning explicitly takes a count per head. |
| 265 | [ParisKV](265-ParisKV.md) | Qwen3-8B sets a 2,048-entry cap and disables CPU offload. Retrieval first becomes possible at 4,612 total positions. |
| 268 | [RaBitQCache](268-RaBitQCache.md) | Python masks dense scores using a cumulative upper bound. The packed CUDA search seeks a lower bound on the mass retained. |
| 270 | [xKV](270-xKV.md) | The accuracy cache multiplies factors back to dense tensors. The selective microbenchmark replaces computed reuse counts with 165. |
| 272 | [MUSTAFAR](272-MUSTAFAR.md) | The 70% setting keeps 40 of 128 distinct nonzero magnitudes. Each tile pads its payload to a multiple of eight half values. |

## Batch 18

| Row | Walkthrough | What changes the interpretation |
|---|---|---|
| 274 | [TaSQ](274-TaSQ.md) | Qwen3 applies a dense map on the cache side at runtime. The decoder inverse folds offline and the packed payload depends on the grouping. |
| 277 | [ReQAT](277-ReQAT.md) | The 89,000-example option takes 5,562 rows before holdout. The calibration mean is collected before rotary embedding and applied after it. |
| 278 | [KVTuner](278-KVTuner.md) | Adaptive search passes force_quant=False. The Vanilla cache stores codes in int8, and the released Qwen layer lists contain duplicates. |
| 279 | [DFloat11 · INT8 comparison](279-DFloat11.md) | The runtime loads packaged PTX and exposes BF16 views of reusable scratch. The INT8 task comparison has no matching branch in this release. |
| 281 | [QeRL](281-QeRL.md) | The single-GPU recipe uses rank 16 and a plain NVFP4A16 modifier. AQN perturbs the sampling engine’s RMSNorms at optimizer steps. |
| 282 | [QWHA](282-QWHA.md) | The activation transform cancels in the dense coefficient norm used for allocation. Position selection then weights coefficients by basis energy. |
| 284 | [When Reasoning Meets Compression](284-When-Reasoning-Meets-Compression.md) | All four behavior accumulators share a tensor. In-place updates combine their attribution numerators. |
| 287 | [ReasoningQAT](287-ReasoningQAT.md) | Interpolating log probabilities gives a quarter of the symmetric divergence at the subclass default. The loss uses the teacher’s top 20. |
| 288 | [Delta-CoMe](288-Delta-CoMe.md) | The requested tail exceeds the decomposition helper’s default rank. The GPTQ import is unresolved locally and ordinary export writes merged bfloat16 weights. |

## Batch 19

| Row | Walkthrough | What changes the interpretation |
|---|---|---|
| 289 | [PRINMIX](289-PRINMIX.md) | A zero-bit rank uses a precision flag and disappears at grouping. Per-channel rounding and diagonal target correction are independent options. |
| 291 | [ParoQuant](291-ParoQuant.md) | Training undoes the rotations on weights. The packed backend rotates activations using reciprocal channel scales and barriers between rounds. |
| 292 | [Disaggregated Quantization](292-Disaggregated-Quantization.md) | The shared route selects activations before one projection. The split variant evaluates two projections for mixed batches and selects outputs. |
| 293 | [PM-KVQ](293-PM-KVQ.md) | The example budget path conflicts with the float parser. The search factors enter the maxima argument. All 65,808 integer reductions match nearest division. |
| 296 | [STEPQuant](296-STEPQuant.md) | Readout and retention statistics use every token. The reconstruction fit samples up to 64 states per layer from every eighth update. |
| 297 | [ZipCache](297-ZipCache.md) | The demo assigns the low precision to the selected 40%. It reconstructs dense KV and refreshes IDs every hundred tokens. |
| 298 | [Lexico](298-Lexico.md) | The example stores FP8 values, int16 atom IDs and int32 row pointers. Both sparse tensors expand for eager attention. |
| 300 | [Not All Bits Are Equal](300-Not-All-Bits-Are-Equal.md) | The HQQ fallback can leave the results label unchanged. GPTQ imports are disabled and the memory estimate omits residual storage. |

## Batch 20

| Row | Walkthrough | What changes the interpretation |
|---|---|---|
| 312 | [Q-Resafe](312-Q-Resafe.md) | The DPO formatter swaps chosen and rejected. The separate AWQ path packs grouped weights without an individual FP16 exception channel. |
| 313 | [Unlearning after PTQ](313-Unlearning-after-PTQ.md) | The Trainer calls the optimizer directly. The scoring backward pass can leave gradients for the next loss. |
| 314 | [Unlearning optimizers](314-Unlearning-optimizers.md) | The hybrid optimizer normalizes directions per tensor and adds an internal Adam update. Missing imports limit the comparison. |
| 319 | [SageAttention](319-SageAttention.md) | GPU dispatch changes the accumulators. Restoring the key-centering shift matters for the returned log-normalizer. |
| 320 | [LUT-GEMM](320-LUT-GEMM.md) | The example passes a weight offset, so the wrapper clears the output and the 32-wide kernel uses entry 255 for the input sum. |

## Batch 21

| Row | Walkthrough | What changes the interpretation |
|---|---|---|
| 325 | [PMPD](325-PMPD.md) | Training stores the prefill cache. Inference extends it before the first scheduling decision and logs the next precision. |
| 326 | [QuantSpec](326-QuantSpec.md) | QuantSpec uses steps of range/15 and range/240. The 8,000-token recipe leaves 65 dense slots and the benchmark lacks a verified rollover. |
| 329 | [SubSpec](329-SubSpec.md) | The Qwen-7B recipe substitutes seven projections per block. Verification scores a 289-position tree and compacts the accepted KV rows. |
| 330 | [Reasoning model serving](330-Reasoning-model-serving.md) | The pilot counts reasoning and answer output for throughput. Its two timers start at different events and its BF16 launchers omit the paper’s KV recipes. |
| 331 | [LeapQuant](331-LeapQuant.md) | The flush runs every decode step, but only complete sixteen-token groups are encoded. The INT8 codes and scale arrays share the FP32 allocation. |
| 332 | [TurboBoA](332-TurboBoA.md) | Only query and key projections get dense output factors. Grid search replaces the initial scales even with adaptive parameters disabled. |
| 336 | [LPLR](336-LPLR.md) | The pseudoinverse uses the rounded sketch, but simulated rounding is deterministic. The model writer installs dense reconstructions. |

## Batch 22

| Row | Walkthrough | What changes the interpretation |
|---|---|---|
| 337 | [Pruning vs Quantization](337-Pruning-vs-Quantization.md) | The fixed-mask example restricts pruning to eight positions. Python calibration consumes just the first batch and expects uppercase MSE. |
| 349 | [Can Compressed LLMs Truly Act?](349-ACBench.md) | A missing edge list yields zero even for the node metric. A parsed pair of unmatched steps can still earn F1 of 0.5. |

## How much has been checked

The conference inventory has 350 rows. The **208 source walkthroughs** cover all 188 rows with code and 20 with partial implementation evidence across 22 batches. They trace 204 distinct repositories. The eight earlier drafts in `preview-eight-new-prompt` count once. The other 200 are new. The [source queue](next-source.tsv) is empty.

| Evidence | Paper rows | What the count includes |
|---|---:|---|
| Source walkthrough | 208 | A specific paper and a traced execution path at an identified revision, including paths with release blockers |
| Source note awaiting a walkthrough | 0 | Shorter source evidence for a method, component or related implementation |
| Documentation only | 8 | No executable implementation of the relevant method identified in the inspected tree |
| Named repository, no local tree | 6 | The named source could not be retrieved for this pass |
| Unmapped | 128 | A matching repository has not been established in the local inventory |

The 216 rows with local files use 213 working trees or snapshots belonging to 212 distinct GitHub repositories. Of these paper rows, 195 refer to Git checkouts and 21 to snapshots. For snapshots, verification uses the saved tree manifest. The short-note status fields count 188 code entries, 20 partial entries and eight documentation-only entries. These fields describe the available evidence independently of walkthrough depth. A partial entry may describe only one component of a release. The [focused implementation guide](../../implementations/README.md) uses its own overlapping set of 48 repositories and 47 papers. Those counts are not additive.

**Deferred cases.** Documentation-only rows are 011, 025, 045, 077, 153, 168, 226 and 246. Named sources without a local tree are 020, 094, 121, 273, 322 and 350. The [method-only notes](source-gaps.md) and [CGSVD paper analysis](025-CGSVD.md) cover eight cases in the first two batches. The other rows without code stay in the full inventory. A missing mapping or checkout gives no evidence that a public release cannot exist.

**Audit boundaries.** The [source verifier](verify.py) checks the inventory and note identifiers, revisions, cited paths, line bounds and literal excerpts. The source text is compared with the identified Git blob or archived manifest, allowing line-ending conversion for checkouts. A matching citation cannot establish that an interpretation is correct. No downloaded model or kernel was run for these walkthroughs. No paper in this list was credited with a complete manuscript or review read on this basis.

The [44 source checks](source_checks.py) read saved settings, labels, source text and Python syntax trees without executing downloaded code. They check whether the documented options reach their intended functions, which tensors and axes enter each calculation, and what gets saved or loaded. Cases include PuDDing’s two label files, E-PMQ’s repeated calibration prompts, KVzip and RaBitQCache thresholds, PM-KVQ’s argument binding, LUT-GEMM’s kernel selection, PMPD’s scheduling loop and ACBench’s scoring denominator.

Two Windows-incompatible filenames in row 029 and one log in 130 reside only in the saved Git objects. Their manifests preserve the original paths.

## Independent numerical checks

The [57 arithmetic tests](checks.py) use synthetic inputs with no model dependencies. The table summarizes the calculations separately from the source audit.

| Question | Result |
|---|---|
| Can the grouping of four LQER examples change a maximum? | Sequence means 10, 0, 8, 0 give 10 individually and 5 in adjacent pairs. Regrouping gives 9. |
| Can ProjQ feedback move a later decision? | One update moves a trailing weight from 0.6 to 0.4. Reusing it changes rounding on the next solve. |
| Does the AQLM incremental score equal the direct output loss? | Five candidates agree under the two formulas. Dropping the cross term reverses the choice between zero and one. |
| Is the AQLM storage count just the index width? | The illustrated 4,096-square layer costs 2.50390625 bits per weight with its FP16 table and scales. The signed index −1 maps back to 65,535. |
| Can cross-block covariance matter after a rotation? | Two matching activation blocks with opposite errors cancel in the full product. The block-diagonal loss is two. |
| Which FPTQuant operations preserve the reference? | Common rotations preserve the RoPE score, while a reflection can change it. The reciprocal RMS recurrence restores the exact sum without epsilon. |
| Does the unfused FPTQuant loss use the mixture? | The symmetric KL calculation gives 1.7578 nats for the two example distributions. Jensen–Shannon gives 0.3681. |
| Can a 1% PV-Tuning limit admit a larger displacement? | Of 101 groups, two compete. One stays unchanged and the crossing group yields 1.5% total displacement. A separate test shows two small buffer updates accumulating into a code change. |
| Does FlatQuant's detached denominator affect direction? | For targets −1 and 3 at a scalar parameter of zero, mean raw gradients give −2. Dividing each gradient by its own batch loss gives a mean of 2/3. |
| Can the order of averaging and taking magnitudes change the any4 ranking? | Two feature columns (10, −10) and (2, 2) score 10 and 2 with absolute values first, but 0 and 2 with averaging first. |
| Can an incorrect NanoQuant sign decoder pass a product check? | Reversing both sign conventions cancels in the product. Reversing one negates it. Compare each factor before multiplying. |
| Can two SERQ paths disagree after the same channel permutation? | For a group peaking at 7, an entry of 0.375 decodes to 0.5 with the simulated scale and zero with the CUDA scale. Both give 0.5 when the peak is 6. |
| Can a value later discarded by LLM.int8() change another code? | In rows (6, 1) and (5, 0.25), the second row’s scale uses 5. The 0.25 receives code 6. Removing the first column before fitting would give 127. |
| Does NuBitQ-OCP score the value that gets installed? | With original weight 1 and decoded weight 1.25, the scored squared error is 0.25 and the installed error is zero for a selected entry. |
| Can the reported outlier statistic recover the raw kurtosis? | For a single token (4, 2, 2, 2), raw kurtosis is 76/49. Centering gives 7/3 and the sample variance after normalization is about 16/9. |
| Does YAQA need the mixed term? | In the two-by-two example it moves the target from 0.32 to 0.53 and flips the nearest integer. Repeating the middle diagonal leaves the answer unchanged. |
| Which PB-LLM feedback sign reduces the quadratic loss? | In the example, subtraction gives 0.16, compared with 0.3733 for addition. A separate check shows how keeping zeros in the binary fitting group changes its center. |
| Does the SliderQuant schedule match the paper’s window count? | On 32 layers, the example gives 21 windows and the paper settings give 33. Changing only an unrounded suffix can also change an earlier code. |
| Can a longer learned prompt change reported perplexity without improving the text predictions? | For 1,023 identical supervised losses, 100 ignored prompt positions reduce the logged example from 10 to about 8.146. |
| Does the SpQR sparse addition always reproduce the simulated replacement? | At scale 0.5 and zero point 0.25 the dense code for zero decodes to −0.125. Adding a saved exception of 4 gives 3.875. |
| Does HBLLM rank by the raw weight norm? | Columns (3, 0) and (2.2, 2.2) reverse order under the implemented proxy. Subtracting the low-band reconstruction leaves the high-band difference unchanged in exact arithmetic. |
| Which SSQR weights need a correction? | With scale 0.5 and zero point 8, both 3.6 and 4.2 get code 15. Only 4.2 gets a correction. A separate HPTQ example distinguishes code length from entropy. |
| Which batches affect the RWKVQuant multiplier mask? | For three equal batches with absolute means 10, 2 and 4, the collector gives 3. The first batch drops out on the second call. |
| How does CodeGEMM read four byte indices? | Indices 1, 2, 128 and 255 pack as `0xff800201`. Both supported tile shapes use 4,096 bytes of partial sums. |
| Can PuDDing’s two losses choose different blocks? | A decrease in the correct answer’s log probability can accompany a larger improvement in its margin over the wrong answer. |
| Can a fixed GLUE mask fail to constrain the saved parameters? | The final step can leave an extra 0.01 at an excluded coordinate in either masking mode in the example. |
| How many old tokens does Scissorhands preserve? | In a 1,024-wide row with 100 positive entries, the sorted cutoff is zero. All 100 count as hits. The hit count can also change after a previous row is normalized again. |
| How do MoEQuant’s gate scores enter the calibration metric? | For two orthogonal inputs of length two, affinities of 0.75 and 0.25 give diagonal entries 3 and 1 before global normalization. |
| Which FP8 bias reproduces the calibrated maximum? | For five mantissa bits and two exponent bits, the release’s sign gives bias 1 at a maximum of 7.875. Substituting the opposite sign changes the recovered maximum by a factor of (63/32)². |
| How many four-bit weights does AdaQuant need at 0.20 of the FP32 budget? | With 100 weights and a choice between four and eight bits, 40 must move to four bits. |
| Can CAT-Q’s scale initialization alone change an assignment? | With 64 ones and 64 threes the raw scale gives all zeros at neutral settings. The centered scale gives 64 codes of each sign. Four example codes pack into byte 100. |
| Can FlexRound change a code while retaining its grid? | At a fixed spacing of 0.25, halving the modifier for 0.6 changes the decoded value from 0.5 to 1.25. |
| Does five-step Cayley iteration preserve exact length? | For a unit step and the two-dimensional rotation generator, the first column is (19/32, 13/16) after five iterations. The exact result is (3/5, 4/5). |
| Can either NestedFP decoder lose a bit at the loader cutoff? | Both recover all 32,400 signed half patterns up to the half-rounded cutoff, including 14 that trigger saturation protection against a rounding carry. |
| How much scale data does QLoRA save? | On 16,384 weights, direct FP32 scales occupy 1,024 bytes. Nested scales use 260 bytes before metadata and the centering offset. |
| Does E-PMQ’s anchor change the continuous solution? | In the two-teacher example the launcher gives 1 and the parser defaults give about 1.98. Equal changes in row counts cancel when the penalty follows the mean diagonal. |
| Does S-Quant’s threshold apply after coefficient quantization? | A coefficient of 0.49 can round to zero in a group peaking at 127. The count stream also adds 160 bits for 32 blocks under the supplied settings. |
| Does the OBQ outlier override always win? | A free exact zero can take priority over a clipped outlier. A separate two-weight case shows a compensation update flipping the second code. |
| Can all three SAGE splits use the same 18 bits? | Every index-radius combination round-trips with both extreme sign bytes through the main and auxiliary fields. |
| What is the ADE probe for a 4,096-square weight at 1/16? | The probe is rank 492 before rounding the final allocation to groups of 128. The integer correction expansion matches the direct product. |
| Which KIVI entries are dense at token 64? | For a 63-token prompt the next query reads 32 dense keys and 33 dense values before closing the key group and removing one value. |
| Does the PolarQuant lookup match Cartesian decoding? | The factored query response agrees for all 256 bytes on a nondegenerate synthetic grid. |
| Does KVzip keep exactly the requested count? | At 0.3 on ten distinct scores the global threshold keeps two. Identical scores all drop below a requested fraction of one. |
| Do the two RaBitQCache paths retain the same mass? | For probabilities 0.50, 0.30 and 0.20 at a target of 0.65, the Python rule retains 0.50 and the minimum covering prefix retains 0.80. |
| How many entries survive MUSTAFAR pruning? | Thresholding 128 distinct nonzero magnitudes at 70% retains 40 before rounding tile payloads up to multiples of eight. |
| Does integer shrinking preserve PM-KVQ’s rounding rule? | All 65,808 legal input codes across 16 to 8, 8 to 4 and 4 to 2 bits agree with nearest division. |
| Can the LUT-GEMM offset reuse the same table? | Entry 255 gives the sum of each eight-value segment. All 256 signed sums in each of four tables and the complete biased three-plane product agree with direct integer arithmetic. |
| Which PMPD precisions does the log count? | A limit of three and a threshold of two give calls at 4, 4, 3, 3 bits and a log of 4, 3, 3 in the absence of an end token. |
| Does ACBench’s shuffled control change energy? | Reversing four logits changes the winning token and leaves the energy unchanged at three temperatures. |
| What is unresolved in CAT? | The paper's two scalar rules give 2 and 0.25 on the same input. This last test checks the manuscript algebra only. |

## Refresh and resume

Run `python -B repository-walkthroughs/checks.py` and `python -B -X utf8 repository-walkthroughs/verify.py --save` from the workspace root. The second command refreshes both TSV files after a clean audit. Run `python -B repository-walkthroughs/source_checks.py` for the structural checks and add `--check-index` to the verifier after rebuilding the paper index. The inventory is keyed by the original [paper table](../../implementations/collection/papers.tsv) and the local source map (workspace file `tmp/repo-sweep/reading-map.tsv`). The short notes (workspace file `implementations/collection/code-readings`) are authoritative for the search index. The additional notes (workspace file `repository-walkthroughs/notes`) retain the four readers' contributions before merging.

The [source queue](next-source.tsv) has a header and no pending rows. The full inventory retains the paper IDs, batch numbers, manuscript links, checked revisions, local paths and evidence gaps. Paths in both tables start at the workspace root. Within each JSONL file, select the object with the matching `row`. If more code becomes available, verify the revision, trace the relevant path, add a numbered walkthrough and refresh the inventory before rebuilding [the paper index](../../build_paper_index.py). Keep the manuscript, official reviews, responses and decisions in their own [reading records](../../reviews/readings/README.md).
