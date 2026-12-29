# PTQ papers and released implementations

Open the detailed source reader (workspace file `ptq/code-walkthroughs/index.html`) · Browse all implementation traces and numerical checks (workspace file `ptq/code-walkthroughs/README.md`)

Sixteen local repositories, reviewed against the paper versions in the [source index](../inbox/source-index.csv). The results distinguish behavior visible in a specific program path from published experiments. A later release can legitimately differ from a paper. A parser default alone cannot establish how a table was produced.

**Start with these controls.** In a grouped GPTQ comparison, implement a grouped nearest-rounding baseline and record the block size. In OmniQuant, log the actual optimizer groups and the target used for each loss. For KIVI, trace cache transitions at the exact token where each buffer fills. These three checks can change the interpretation of an accuracy comparison before any additional tuning.

The [independent numerical checks](check_ptq_math.py) use synthetic arrays and one arithmetic check of reported GPTAQ results. The comparisons below combine source inspection with those examples. No cloned code, models, external datasets or GPU kernels were run.

## What the release changes

| Method | Type of finding | What to hold fixed |
|---|---|---|
| GPTQ | Grid refresh, comparison baseline, export and evaluation behavior | Grid grouping, compensation block size, exact tokens, serialized layout |
| AWQ | Search endpoints and module-specific behavior | Search grid, inspection scope, clipping coverage |
| SmoothQuant | Multiple entry points with different quantizers | Activation and weight axes, dynamic or fixed scales, attention inputs |
| OmniQuant | Learning rates, optimizer steps and extra loss differ by configuration | Actual learning rates, epoch count, target paths, updates per block |
| SpinQuant | Sign convention and finite solver | Transposition, learning rate cap, random state, orthogonality drift |
| SpQR | Direction of a command-line option's effect | Observed outlier mask, threshold normalization, leave-one-out setting |
| OWQ | Discrete column counts change the realized budget | Layer widths, selection ratios, physical layout |
| SqueezeLLM | Sparse recipe and strict rank cutoff | Union of sparse masks, source of gradient scores |
| AQLM | Logical bits differ from storage during quantization | Index dtype, packing, scale and codebook overhead |
| KIVI | Current attention and persisted cache use different precision at flush time | Prompt length modulo residual length, value eviction, bytes at every step |
| GuidedQuant | Saliency definition and gradient-cache reuse | Score definition, group count and cache contents |
| QuaRot | README example differs from paper settings | Activation clipping, KV clipping and group sizes |
| KVQuant | Calibration masking order and fixed sequence stride | Sink positions and fitted thresholds |
| VPTQ | GEMV dispatch depends on flattened token count | Actual batch, sequence length and kernel |
| DeepCompressor | QoQ recipes include smoothing overrides | Final configuration and scale representation |
| OmniServe | Metadata buffers and benchmark protocol | Allocated bytes, batch, warmup rounds and prompt lengths |

## 1. GPTQ

### Dynamic groups can use a stale range

[Paper](https://arxiv.org/pdf/2210.17323v2) p.8, lines 677–678 describes setting group parameters during quantization using the current updated weights. [gptq.py](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py) lines 60–61, 106–143 defaults to processing 128 input columns per block. It clones the block into `W1`, reads a column from that clone, and applies each update to the clone. The call to `find_params` for a new dynamic group reads from the outer `W`. The outer tail is updated after completing the block.

For a group of 32 columns starting at index 32, updates from columns 0–31 are already in `W1`. They are absent from the range estimated from `W`. With aligned 128-column groups and 128-column blocks, the estimator sees all previous blocks at group boundaries. With `--static-groups` the grids come from a separate prepass before activation sorting, by design [lines 77–93, 120–128](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py).

**Worked example, test 16.** Use four weights $(0.1,1,0.4,1)$, two-bit affine groups of size two and one block of size four. Set $X=I_4$ except $X_{1,4}=3$ with indices starting at one. The first group rounds to $(0,1)$. Compensation adds $0.3$ to the last weight, giving a live second group $(0.4,1.3)$. The outer snapshot gives step $1/3$ and outputs $(1/3,1)$. Refreshing the group gives step $1.3/3$ and outputs $(1.3/3,1.3)$. The example omits damping and uses exact arithmetic up to float64 roundoff.

**Synthetic comparison.** In the [32-seed pilot](../research_opportunities/pilot/README.md), W3G32 with equal token weights changed 12.26% of the codes after refreshing the range. Mean balanced held-out error changed by −0.024%, with paired bootstrap interval −0.655% to +0.646%. W3G128 reproduced the block-start values exactly. Changing the calibration mixture had a larger effect in this simulation. Length and domain vary together, so the latter effect cannot be attributed to length alone.

**Independent check.** From the directory containing `ptq`, run `python -B ptq/research_notes/check_pilot.py`. The [checker](check_pilot.py) draws the same inputs, factors the damped Gram in reverse order, updates the full tail after every column, evaluates outputs on the token matrices and recalculates both summaries using seed counts for each bootstrap resample. It reads the three CSV files without importing the pilot. All recorded fields passed at absolute tolerance $10^{-10}$. Across 768 domain losses, the largest absolute difference here was $4.16\times10^{-17}$. This checks the numerical calculation under the specified assumptions. It leaves the real-model effect open.

**Model experiment.** Compare W3G32 at block sizes 32 and 128, then repeat at 128 with a range estimated from the compensated group. Run W3G128 as a control, keep column order and data fixed, and disable activation sorting for the first pass. Count changed codes, changed ranges, layer error on a common holdout, and paired token losses. Report the smallest effect of practical interest and a paired interval before drawing a conclusion about equivalence.

### The OPT nearest-rounding path ignores group size

The published baseline uses a shared asymmetric per-row grid [p.6, lines 424–443](https://arxiv.org/pdf/2210.17323v2). The [OPT path](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/opt.py) passes `args.groupsize` into GPTQ at lines 101–105. With `--nearest` it refits one quantizer over each full matrix with `perchannel=True` at lines 182–193. No groupsize enters that branch. Pairing a grouped GPTQ result with this baseline changes both the optimization and the quantization granularity.

For an algorithm-only comparison, first compute common per-group grids on the unmodified weights and use those in both methods. A second comparison may permit dynamic grids. Report that comparison separately.

### Export is a distinct experiment

The same OPT script stores a single quantizer object per linear module [lines 101–108](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/opt.py), evaluates before saving [465–477](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/opt.py), and calls `opt_pack3` with each quantizer's scale and zero [228–240](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/opt.py). The [packer](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/quant.py) lines 141–158 allocates a three-bit code layout and scale/zero buffers shaped by output rows. This path does not supply the complete set of dynamic grids for a grouped matrix. Measure logits after reloading the actual exported artifact before transferring fake-quantized results to inference claims.

### Dataset and denominator

[Appendix A.2.1](https://arxiv.org/pdf/2210.17323v2) p.13, lines 1108–1113 describes concatenating validation texts with two line breaks and evaluating non-overlapping 2,048-token segments. The defaults in [datautils.py](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/datautils.py) use WikiText-2 test data at lines 10–18, PTB validation at 32–40 and 256 sampled C4 windows at 82–94. The `--new-eval` route in [opt.py](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/opt.py) lines 465–471 changes PTB and C4 to different paths [datautils.py, 102–110, 124–153](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/datautils.py). This change is documented in the [release notes](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/README.md) lines 17–23.

The evaluator uses complete segments and shifted labels [opt.py, 127–128, 217–225](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/opt.py). The multiplication by segment length cancels against the final denominator because all segments have equal length. Its mean scores $c-1$ target tokens per segment. Save the exact target positions and each segment's summed log loss. Test 15 illustrates the distinction.

## 2. AWQ

[Equation 5](https://arxiv.org/pdf/2306.00978v6) p.5, lines 649–669 describes a search over $[0,1]$ using per-input-channel mean absolute activation and a subsequent clipping step.

- [auto_scale.py](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_scale.py) lines 29–30, 111–147 computes the statistic and tests 20 values $0,0.05,\ldots,0.95$. It floors channel factors at $10^{-4}$ and normalizes by the geometric mean of the largest and smallest. The endpoint 1 is absent. Lines 158–164, 226 and 246 allow an attention or MLP module to supply the measured output.
- [auto_clip.py](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_clip.py) lines 12–23, 39–49, 67–79 tests shrink factors 1 through 0.55 in steps of 0.05 with the default settings. It compares groupwise dot products on strided samples and skips names matching query/key patterns or `Wqkv`. The sum of squared group errors omits cross-group interference in the full dot product.
- [pre_quant.py](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/pre_quant.py) lines 193–234 obtains the next block input before applying the current block's scale and clipping changes. Replaying a quantized prefix would change the calibration distribution.

A useful report gives the winning exponent histogram, clipping coverage by module and the fraction of groups at either search boundary. A different exponent grid or full-prefix replay counts as a changed recipe.

## 3. SmoothQuant

[Paper](https://arxiv.org/pdf/2211.10438v7) p.4, Eq. 4, lines 389–407 defines the migration scale, and p.5, lines 438–449 distinguishes O1 per-token dynamic, O2 per-tensor dynamic and O3 per-tensor static activations with per-tensor weights in that table. Lines 493–505 describe a 512-sentence calibration procedure.

[smooth.py](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py) lines 19–45 takes weight maxima over all projections sharing the normalization and clamps scales. It divides the normalization gain and bias and multiplies each projection. This is the smoothing transformation. The simulation path makes additional choices.

- The generic [fake_quant.py](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/fake_quant.py) wrapper at 313–328 defaults to per-channel weights, per-token activations and `quantize_bmm_input=False`. It passes these values through to the OPT helper.
- Calling `quantize_opt` directly with no overrides uses per-tensor weights and activations with attention-input quantization enabled [lines 141–142](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/fake_quant.py).
- The per-tensor activation routine recomputes its maximum on the incoming tensor [lines 38–44](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/fake_quant.py). This gives dynamic scales. A static O3 evaluation needs an independently checked fixed-scale path. The forward routine at lines 104–106 performs a floating-point linear operation on simulated values.

A claim about integer throughput requires a packed kernel and a matching baseline. Test 07 separately checks which tensor-range product the ideal smoothing equation preserves.

## 4. OmniQuant

[Paper](https://arxiv.org/pdf/2308.13137v3) p.7, lines 698–706 specifies AdamW, zero weight decay, LWC learning rate 0.005 and LET 0.01. It describes 128 WikiText-2 segments of 2,048 tokens, batch size 1, 20 epochs generally and 40 for W2A16.

| Source | LWC rate | LET rate | Epochs | Loss and flags |
|---|---:|---:|---:|---|
| Paper, general settings | 0.005 | 0.01 when active | 20 or 40 | Weight-only LLaMA uses LWC |
| [Parser](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/main.py), 198–218, 243–244 | 0.01 | 0.005 | 10 | Both switches default off. Positive epochs require at least one |
| [Llama-2-7b W3A16G128](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/scripts/Llama-2/Llama-2-7b/w3a16g128.sh), 1–4 | 0.01 | Off | 20 | LWC |
| [Llama-2-7b W2A16](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/scripts/Llama-2/Llama-2-7b/w2a16.sh), 1–4 | 0.01 | Off | 40 | LWC and augmented loss |
| [Llama-2-7b W4A4](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/scripts/Llama-2/Llama-2-7b/w4a4.sh), 1–5 | 0.01 | 0.001 | 20 | LWC and LET, initial migration exponent 0.75 |

These script rates follow the parser when no override appears. The [parameter selectors](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/utils.py) lines 8–21 separate smoothing parameters from clipping bounds. The [optimizer](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py) lines 247–248 passes each named rate to the corresponding group. This rules out a simple swap of variable names at that call site.

At [lines 162–164, 208–215 and 254–262](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py), augmented loss adds the discrepancy to a second target computed by a full-precision block on compressed-prefix inputs. For equal weights and fixed targets $a,b$,

$$\|y-a\|^2+\|y-b\|^2=2\|y-(a+b)/2\|^2+\tfrac12\|a-b\|^2.$$

This moves the target and doubles the curvature of the summed squared error. Test 18 checks the identity. AdamW, mixed precision and clipping can affect how the loss scale changes updates. Compare a single target, the mean-target loss, and the two-term sum with logged gradient norms. At 128 samples and batch size one, 20 versus 40 epochs imply 2,560 versus 5,120 optimizer iterations per trained block under the loop at lines 251–269. These are derived counts. Wall times require timing the run.

## 5. SpinQuant

[Equations 3–4](https://arxiv.org/pdf/2405.16406v4) pp.5–6, lines 351–382 give an orthogonal Cayley map. With a square orthogonal matrix $R$, the displayed generator reduces to $Y=(GR^\top-RG^\top)/2$. Taking $G$ to be the positive Euclidean gradient gives $\langle G,YR\rangle=\|Y\|_F^2$ at step zero. Orthogonality by itself therefore leaves the direction of optimization unresolved.

The [training entry point](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/optimize_rotation.py) line 109 requests the Stiefel path. The [optimizer](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/optimizer.py) lines 33–39, 136–171 normalizes rows, occasionally applies a QR retraction, forms a momentum expression using a **negative transposed gradient**, caps the step using a matrix norm, takes five fixed-point refinements and transposes back. Test 08 isolates the sign at identity. A faithful comparison logs actual step sizes, the Python random seed for the QR branch, objective changes and $\|R^\top R-I\|_F$. The sign observation concerns the paper's literal formula. It does not show ascent in the released optimizer.

## 6. SpQR

[Paper](https://arxiv.org/pdf/2306.03078v1) p.18, lines 1538–1551 describes a decreasing outlier count as the relative threshold rises. [Command-line help](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/main.py) lines 517–525 suggests the opposite. In [spqr_engine.py](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py) lines 129–130 the threshold multiplies a layer-specific scale. Lines 146–170 optionally estimate a preliminary leave-one-out mask before fitting statistics. Lines 204–244 then check whether the squared normalized error exceeds the threshold. At fixed residuals and scale the gate selects fewer or equal entries as the threshold increases. Refit statistics and feedback can change those residuals across runs.

The paper's example includes `--fit_quantizer_without_outliers`. The local [parser](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/main.py) lines 517–546 instead exposes `--simplified_outliers` to disable the leave-one-out procedure. Report the final observed mask density and serialized size, and distinguish the preliminary range-fitting mask from the final sparse weights.

## 7. OWQ

[Appendix D.2](https://arxiv.org/pdf/2306.02272v4) pp.12–13, lines 1920–1950 derives a continuous replacement budget and adjusts feed-forward layers. The [implementation](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/main.py) lines 70–86 distributes this budget among enabled modules and rounds odd column counts up to even. [model_config.json](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/model_config.json) lines 2–4 gives OPT ratios of 1 for attention, 0.25 for each feed-forward projection. [misc.py](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/owq/utils/misc.py) lines 123–138 enables all six modules by default.

For width 4,096, base precision 3 and target 3.01, the counts are $(6,6,6,6,2,6)$ in query, key, value, output, fc1 and fc2 order. The first feed-forward matrix has four times as many output rows. The protected fraction is $38/(12\cdot4096)$ and the replacement estimate is 3.01005046 bits. Test 17 reproduces the arithmetic. A zero-filled low-precision matrix plus a sparse FP16 side array incurs extra bytes, addressed separately by the [paper](https://arxiv.org/pdf/2306.02272v4) lines 1772–1781.

Selection is also configurable. [main.py](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/main.py) lines 125–135 computes a per-column squared weight error unless disabled. [recon.py](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/owq/recon.py) lines 60–82 then optionally multiplies the input diagonal by that error. Record this flag before comparing protected indices.

## 8. SqueezeLLM

The local source is [OutlierSuppressionPlus.txt](https://arxiv.org/pdf/2306.07629v4). Page 6, lines 656–665 reports **0.45% combined sparsity** from 0.05% sensitive and 0.4% outlier values. The [quantization README](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/README.md) lines 64–71 describes a 0.45% outlier configuration plus 0.05% sensitive values. An early warning at line 5 and later instructions disagree about sparse support. The following observations concern source paths that exist in this snapshot.

1. [generate_outlier_config.py](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/generate_outlier_config.py) lines 44–57, 65–77 computes symmetric quartile-based thresholds, then reports an observed percentage rounded for the file name.
2. [outliers.py](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/squeezellm/outliers.py) lines 14–23, 52–60, 89–111 selects sensitive entries first and zeros them before applying magnitude thresholds. Their intersection matters. A strict greater-than test against the $k$th largest score selects $k-1$ entries for distinct scores, and potentially fewer with ties. Test 19 illustrates that rule for $k=3$.
3. The [gradient instructions](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/README.md) lines 17–20 expect squared gradients. [nuq.py](https://github.com/SqueezeAILab/SqueezeLLM/blob/a5fd71f353bf569feb7b55737c1c1493e78e8f31/quantization/nuq.py) lines 50–57 and 162–176 uses loaded scores as K-means sample weights, masks zero weights and falls back to uniform weights when the sum is zero. Squaring the serialized scores again would change the importance metric.

Count distinct nonzeros in the final sparse artifact. Separate the two masks, their overlap and indexing bytes. The README's two percentages do not determine the final density.

## 9. AQLM

[Appendix H](https://arxiv.org/pdf/2401.06118v4) p.18, lines 2590–2606 estimates logical bits using half-precision codebooks and scales. The line listing the code cost omits the multiplicity $M$, while Eq. 10 and the numerical example include it. The [estimator](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py) lines 256–281 also multiplies by the number of codebooks. Test 09 gives 2.00223214 bits per parameter for the stated 8,192-to-28,672 projection with two 8-bit codebooks of length 8.

The class constructor [lines 43–59, 110–124](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py) defaults to storing codes in int32 and can cast narrower codes for indexing. Two int32 indices per eight weights occupy eight bits per weight for indices alone while held in that tensor. The final packed deployment format can be much smaller. [Lines 77–94](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py) also distinguish one scale per output group from scales per input/output group pair. Report separately the model's logical rate, bytes on disk after conversion, persistent device allocation and peak fitting memory.

## 10. KIVI

[Appendix A](https://arxiv.org/pdf/2402.02750v2) p.12, Algorithm 1, lines 1592–1630 appends a token, compresses a full key block and evicts the oldest excess value before computing attention. The LongBench trace (workspace file `ptq/code-walkthroughs/details/KIVI.md`) follows the FlashAttention subclass. In [llama_kivi.py](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L323-L399) it computes current logits before compacting the remaining keys and computes the output before packing the oldest excess value. The other implementation uses the same ordering at lines 121–144 and 165–187. This gives the current query access to higher-precision data at a transition. The persisted cache still has the expected buffer sizes.

**Boundary example, test 14.** Consider residual length and group size 32 and one active key channel with 30 zeros, a one and a final 0.49. Scale the query so its logits equal these values. Let only the last value contribute a one. Compressing keys first maps 0.49 to $1/3$ on the two-bit grid. The last attention weight is $e^t/(30+e+e^t)$, or 0.040910 at $t=1/3$ versus 0.047519 at $t=0.49$. This is a single synthetic head, with no claim about benchmark-sized effects.

**Persistent storage.** [llama_kivi.py](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py) lines 193–220 keeps $T\bmod R$ key tokens and $\min(T,R)$ value tokens in full precision. [new_pack.py](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/new_pack.py) lines 228–252 retains a scale and minimum in the input dtype. For equally sized keys and values, two-bit payloads, groups of 32, 16-bit residuals and metadata, and aligned packing, the mean stored bits per scalar for $T>0$ is

$$3+13\,\frac{(T\bmod R)+\min(T,R)}{2T}.$$

At $T=1024,R=32$ this is 3.203125. At $T<R$ it is 16. The expression excludes allocator padding, transient buffers, headers and attention workspace. A controlled test should force the same token stream on both variants, sample lengths $R-1,R,R+1,2R$, and log current logits, evicted values, next-step logits and resident bytes.

## 11. GuidedQuant

[Paper](https://arxiv.org/pdf/2505.07004v4) p.5, lines 754–786 and 831–843 groups consecutive output channels and averages squared gradients. The calibration section on p.8, lines 1467–1469 uses 1,024 RedPajama sequences of 4,096 tokens. The [first-stage script](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/scripts/run_sqllm.sh) lines 13–16 requests that workload, or 4,194,304 token positions.

The [gradient collector](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/gradients.py) lines 20–22 and 98–110 has comments describing a mean absolute gradient. The actual hook casts to FP32, multiplies by $10^3$, **squares**, groups contiguous channels, averages and stores the result as BF16 on the CPU. This agrees with the paper. For gradient pairs $(2,0)$ and $(1.1,1.1)$, absolute means rank the second higher while squared means rank the first higher. Test 25 checks this without the common scale.

There is a separate cache issue. [main.py](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/main.py) lines 94–104, 124 and 136–149 includes group count in the saliency directory, but omits it from the gradient cache name. [gradients.py](https://github.com/snu-mllab/GuidedQuant/blob/62bf3b8d6b54693ecccca6c7bbb32b3fcaded953/any_precision/quantization/gradients.py) lines 48–51 returns immediately when that gradient file exists. Changing $g$ can therefore reuse valid weight gradients while skipping creation of the newly requested saliency files at lines 175–206. Use separate cache directories for each input draw and verify the shape and existence of every saliency tensor before interpreting a group-count ablation.

## 12. QuaRot

[Paper](https://arxiv.org/pdf/2404.00456v2) p.7, lines 422–432 uses symmetric per-token activation quantization with a 0.9 clipping ratio and asymmetric KV quantization with groups of 128 and ratio 0.95. It specifies weight clipping selected by a squared-error search.

The [example command](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/README.md) lines 34–38 enables rotation, W4, A4, K4, V4 and weight clipping. At [utils.py](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/utils.py) lines 97–105 and 135–153 the omitted activation and cache clipping ratios default to 1.0. Key and value groups default to −1, and their asymmetric flags are false. The [entry point](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/main.py) lines 86–124 passes these settings to the value and post-RoPE key quantizers. [rotation_utils.py](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py) lines 280–303 handles token-wide and head-wide key grouping by different reshapes.

To approximate the paper's setup on the Llama-2-7B example, add `--a_clip_ratio 0.9 --k_clip_ratio 0.95 --v_clip_ratio 0.95 --k_groupsize 128 --v_groupsize 128 --k_asym --v_asym` to the example. Verify head size before transferring the flags to another model. Run a four-cell check varying clipping and cache granularity independently while keeping the rotation fixed. The provided example is a useful smoke test for the simulation.

## 13. KVQuant

[Paper](https://arxiv.org/pdf/2401.18079v6) p.6, lines 390–401 says that protecting the first token also excludes it from fitting the nonuniform datatype and offline key scales. The LLaMA [simulator](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/llama_simquant.py) lines 266–283, 336–348, 384–392 and 410–421 exposes separate flags for outlier handling, sequence length and initial FP16 tokens.

On the ordinary uncapped per-channel branch of [simquant_module_quantizer.py](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/kvquant/simquant_module_quantizer.py), lines 412–418 and 463–495 compute thresholds on the flattened data. The initial-token mask is applied **after** those percentiles, before the codebook fit. The effect is easy to see with the dense min–max option. For one key channel and sequences $(100,0,1,2)$ and $(60,1,2,3)$, the two-bit step is $100/3$ on all values and 1 when the first token of each sequence is excluded. Masking the first tokens after computing the range cannot recover that finer step.

A second assumption concerns sequence length. The collector flattens tokens at lines 386–398, then lines 443–446 and 492–495 use a stride of 2,048 to mark initial positions. This matches the [provided 2,048-token example](https://github.com/SqueezeAILab/KVQuant/blob/57a238357f0ffe50084670fcd5781c9848f80ea2/quant/README.md) lines 31–36. For two sequences of four tokens, the expected indices are 0 and 4. Only index 0 falls within the array using the hard-coded stride. Test 24 illustrates both issues. The optional capped branch also constructs 32,768 median rows at line 448. Check the actual calibration shape before altering sample count or sequence length. These findings concern calibration of this LLaMA path.

## 14. VPTQ

[Appendix D.2](https://arxiv.org/pdf/2409.17066v2) p.16, lines 3305–3315 describes reconstructing dense weights for long prompts and using fused dequantization with a matrix-vector product for decoding. Page 9, lines 1268–1278 discusses decode throughput. [VQuantLinear.forward](https://github.com/microsoft/VPTQ/blob/942c3151026c26a5fae62807c65c630ff19e3893/vptq/layers/vqlinear.py) lines 351–388 dispatches to [quant_gemm.py](https://github.com/microsoft/VPTQ/blob/942c3151026c26a5fae62807c65c630ff19e3893/vptq/ops/quant_gemm.py) lines 188–274. This entry point chooses fused GEMV when the optional CUDA operations are installed **and** the flattened input has fewer than three rows. The other path reconstructs weights, then calls `F.linear`.

For a tensor shaped $(B,T,d)$, the test is $BT<3$. One sequence decoding one token can take the fused path. A batch of three sequences decoding one token each crosses the threshold. A throughput report should identify the operator selected at the measured batch size. The separately defined `quant_gemv_v2` routine has its own conditions. The local snapshot is the main branch. The [README](https://github.com/microsoft/VPTQ/blob/942c3151026c26a5fae62807c65c630ff19e3893/README.md) lines 254–256 points to a separate algorithm branch for the fitting procedure, which was outside this review.

## 15. DeepCompressor · the QoQ fitting and export path

[QServe](https://arxiv.org/pdf/2405.04532v3) pp.5–6, Eq. 5, lines 858–878 and 931–955 describes a per-channel FP16 first scale, four-bit group payload, four-bit group zero point and an eight-bit group scale. The compared baselines can use different scale layouts at the same nominal G128 setting [p.12, lines 2356–2363](https://arxiv.org/pdf/2405.04532v3).

The [G128 configuration](https://github.com/mit-han-lab/deepcompressor/blob/69f3473f5e1c1504bae35cc50c7858ef900a9b17/examples/llm/configs/qoq-g128.yaml) lines 1–47 sets 128 samples of length 1,024, two weight quantization levels and GPTQ blocks of 128. The [per-channel configuration](https://github.com/mit-han-lab/deepcompressor/blob/69f3473f5e1c1504bae35cc50c7858ef900a9b17/examples/llm/configs/qoq-gchn.yaml) lines 1–28 has one weight level and an explicit grid search over ranges. Both configurations specify 131,072 calibration positions before filtering or overrides. Paper Table 2's 2,048-token length is for evaluation. For Llama-2-7B the [example launchers](https://github.com/mit-han-lab/deepcompressor/blob/69f3473f5e1c1504bae35cc50c7858ef900a9b17/examples/llm/scripts/qoq.sh) lines 4–5 and 48–49 override the smoothing coefficients to $(0.05,0.95)$ and $(0.2,0.8)$ respectively. The two example recipes therefore change more than the group size.

The [converter](https://github.com/mit-han-lab/deepcompressor/blob/69f3473f5e1c1504bae35cc50c7858ef900a9b17/deepcompressor/backend/qserve/utils.py) lines 97–144 and 177–179 rounds the group subscale, checks that it lies in $[0,127]$ and stores both subscale and additive offset in int8. [convert.py](https://github.com/mit-han-lab/deepcompressor/blob/69f3473f5e1c1504bae35cc50c7858ef900a9b17/deepcompressor/backend/qserve/convert.py) lines 44–55 names the output buffers. An eight-bit signed container can represent all the scale values in the example range calculation on p.5, lines 902–908. The interpretation of the offset and its allocated bytes matter for interoperability.

## 16. OmniServe · serving the QoQ representation

The [linear layer](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/omniserve/modeling/layers/quantized_linear/w4a8_linear.py) lines 28–99 allocates two four-bit weights per byte, one FP16 scale per output row and either another FP16 offset per row or two int8 arrays for group scales and offsets. For 4,096 input features and no padding, bias or ancillary tensors, test 26 derives these rates.

| Counting convention | Arithmetic | Bits per weight |
|---|---|---:|
| Paper's G128 fields if tightly packed | $4+(8+4)/128+16/4096$ | 4.09765625 |
| Allocated G128 buffers | $4+(8+8)/128+16/4096$ | 4.12890625 |
| Allocated per-channel buffers | $4+32/4096$ | 4.0078125 |

The [paper](https://arxiv.org/pdf/2405.04532v3) p.12, lines 2385–2400 explicitly compares peak achievable throughput within a memory budget, with 1,024 input and 512 output tokens. It uses per-channel weights on A100 and per-group weights on L40S. The [A100](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/scripts/qserve_benchmark/benchmark_a100.sh) and [L40S](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/scripts/qserve_benchmark/benchmark_l40s.sh) scripts, lines 15–25 in both, follow those choices and also set model-specific batches. For Llama-3-8B, these are 256 and 128. The comparison mixes hardware, format and concurrency.

[The benchmark loop](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/qserve_benchmark.py) lines 28–72 and 84–121 creates profiling requests before the synchronized time interval, includes the context-stage step, counts returned outputs, and writes all three rounds even though the first two are labeled warmups. [The engine](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/omniserve/engine/llm_engine.py) lines 338–347 and 586–591 constructs random prompt token IDs and uses simplified benchmark postprocessing. Preserve individual round labels. For a latency claim, add a fixed-batch measurement with real prompts, separate time to first token from decode intervals, and run model-quality checks on the exported checkpoint.

## Snapshot register

The following commits identify the local source trees. The inspected program files showed no tracked changes. OmniQuant had a pre-existing change to an image file outside the code inspected.

| Local path | Commit |
|---|---|
| gptq (workspace file `ptq/codebases/gptq`) | `2d65066eeb06a5c9ff5184d8cebdf33662c67faf` |
| llm-awq (workspace file `ptq/codebases/llm-awq`) | `d6e797a42b9ef7778de8ee2352116e0f48a78d61` |
| smoothquant (workspace file `ptq/codebases/smoothquant`) | `c61476d728e42ae0d8a35e7e78494edcac3237b5` |
| OmniQuant (workspace file `ptq/codebases/OmniQuant`) | `feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14` |
| SpinQuant (workspace file `ptq/codebases/SpinQuant`) | `8f47aa3f00e8662caf1a484153920a07e5281c3a` |
| SpQR (workspace file `ptq/codebases/SpQR`) | `543d10e56f921e5eeb10d5f0aaaccd30b6662d0e` |
| owq (workspace file `ptq/codebases/owq`) | `03cfc9941cfbe951ca7dbc614c66bc625fbb9857` |
| SqueezeLLM (workspace file `ptq/codebases/SqueezeLLM`) | `a5fd71f353bf569feb7b55737c1c1493e78e8f31` |
| AQLM (workspace file `ptq/codebases/AQLM`) | `e79a896ed6656fe4ed06193d42d004e7d0bbdbb2` |
| KIVI (workspace file `ptq/codebases/KIVI`) | `876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6` |
| GuidedQuant (workspace file `ptq/codebases/GuidedQuant`) | `62bf3b8d6b54693ecccca6c7bbb32b3fcaded953` |
| QuaRot (workspace file `ptq/codebases/QuaRot`) | `5008669b08c1f11f9b64d52d16fddd47ca754c5a` |
| KVQuant (workspace file `ptq/codebases/KVQuant`) | `57a238357f0ffe50084670fcd5781c9848f80ea2` |
| VPTQ (workspace file `ptq/codebases/VPTQ`) | `942c3151026c26a5fae62807c65c630ff19e3893` |
| deepcompressor (workspace file `ptq/codebases/deepcompressor`) | `69f3473f5e1c1504bae35cc50c7858ef900a9b17` |
| omniserve (workspace file `ptq/codebases/omniserve`) | `02b2925aa6fa3b92b06316a1524b7f38922cd9c8` |
