# Quantizing routed experts to 1.5–3 bits at a fixed storage budget

Research cutoff 26 December 2026. This is a literature and artifact audit with proposed experiments. All accuracy, perplexity and timing observations come from the linked sources. The byte arithmetic is mine. No checkpoints were run.

**First bet. Fit the down-projection scales and offsets of co-routed experts together, then change the discrete codes only when the improvement survives refitting on a second set of documents.** This is a small change to an unusually strong baseline with a clear disproof. RTAQ already reassigns codes, refits each row against its expert's input covariance and then fits one scalar gain per expert. Its [released correction loop, lines 177–224](https://github.com/kaist-flexml-lab/RTAQ/blob/main/src/stage3_correct.py#L177-L224) evaluates each expert in isolation. At deployment the objective is the error of a sum of gated nonlinear functions. An independent row fit on the *same inputs* with the *same amount of search* is the most important control. If that removes the gain, drop the collaboration claim.

**Second bet. Use exact sign symmetries of SwiGLU to choose what the existing affine offsets can repair.** A down-projection row offset ordinarily adjusts one fixed direction, the all-ones vector. Flipping an up-projection row together with its corresponding down column changes that direction without changing the unquantized function. Select the signs from routed residuals. This can test the private-basis hypothesis of GLUQuant in an autoregressive model with no new runtime factors.

**Large-model bet. Refit a released spectral model in its packed format.** BitsMoE ships a [235B Instruct-2507 model](https://huggingface.co/zjiayu064/Qwen3-235B-A22B-Instruct-2507-BitsMoE-1.6bit) whose 13 weight shards total **66,532,719,112 bytes**. Its public pipeline stops short of producing new quantizations. An algorithm that edits the existing projection bases in place can test a 235B claim without reproducing its global integer program. Start on the corresponding 30B and 80B releases.

**Why these bets**. Global allocation, joint projection scoring, arbitrary scalar levels, learned rank budgets, shared bases, router fine-tuning and explicit protection of termination experts each have close precedents. The newest allocation paper also finds only a 1.1% KL gain from expensive joint search on Qwen3-30B at nominal 2 bits, versus 25% at 1.5. Test near 2.0–2.25 **physical routed bits** first, then at 1.65–1.80 where the budget is binding. A project built around a better expert ranking alone has to beat a much larger field.

## Storage audit and reproducible targets

Let `P` be the count of scalar parameters in the specified source checkpoint, `N = 3 L E d m` the routed gate/up/down count for these three models, and `B` the actual sum of serialized weight shard bytes. Report `8B/P`, the exact sum of bytes for the routed branch divided by `N/8`, and the change in both against the control. A second ledger should include the weight index and every format-specific side file needed to load the model. Use the same shard-size policy and tensor names when comparing algorithms. Report peak resident weights, temporary decode memory, KV cache, host-resident corrections and any change in active FLOPs separately.

### Public BitsMoE releases

The table uses decimal bytes, including safetensors headers. The last column divides by the original public checkpoint tensor count. It is a checkpoint ratio, including any auxiliary modules. It does **not** identify the routed format. Each row links the base architecture and compressed listing.

| Model and advertised expert precision | Source P | Routed N | Weight shards B | Index JSON | 8B/P |
|---|---:|---:|---:|---:|---:|
| [Qwen3-30B-A3B-Base](https://huggingface.co/Qwen/Qwen3-30B-A3B-Base/blob/main/config.json) [2.0](https://huggingface.co/zjiayu064/Qwen3-30B-A3B-Base-BitsMoE-2bit/tree/main) | 30,532,122,624 | 28,991,029,248 | 11,232,620,836 | 15,542,330 | 2.9432 |
| [Qwen3-Next-80B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/config.json) [2.0](https://huggingface.co/zjiayu064/Qwen3-Next-80B-A3B-Instruct-BitsMoE-2bit/tree/main) | 81,324,862,720 | 77,309,411,328 | 27,000,030,738 | 62,466,350 | 2.6560 |
| [Qwen3-235B-A22B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-235B-A22B-Instruct-2507/blob/main/config.json) [1.6](https://huggingface.co/zjiayu064/Qwen3-235B-A22B-Instruct-2507-BitsMoE-1.6bit/tree/main) | 235,093,634,560 | 227,096,395,776 | 66,532,719,112 | 31,199,148 | 2.2640 |

**Evidence and repeat procedure.** I read the public [30B](https://huggingface.co/api/models/zjiayu064/Qwen3-30B-A3B-Base-BitsMoE-2bit/tree/main), [80B](https://huggingface.co/api/models/zjiayu064/Qwen3-Next-80B-A3B-Instruct-BitsMoE-2bit/tree/main) and [235B](https://huggingface.co/api/models/zjiayu064/Qwen3-235B-A22B-Instruct-2507-BitsMoE-1.6bit/tree/main) file inventories and separate model metadata. The API reported these base and quantized revisions on the audit date. Only metadata was required. The listing returned 3, 6 and 13 shards respectively.

```python
import json
import urllib.request

def metadata(path):
    with urllib.request.urlopen("https://huggingface.co/api/models/" + path, timeout=90) as stream:
        return json.load(stream)

rows = [
    ("Qwen3-30B-A3B-Base", "2bit", "1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9",
     "427c5412d877db5b96b610475e04d317d581c82b", 3, 11232620836),
    ("Qwen3-Next-80B-A3B-Instruct", "2bit", "9c7f2fbe84465e40164a94cc16cd30b6999b0cc7",
     "ddd2061631550fb31b9b0798bf027d3d6cee9d8a", 6, 27000030738),
    ("Qwen3-235B-A22B-Instruct-2507", "1.6bit", "ac9c66cc9b46af7306746a9250f23d47083d689e",
     "6ce357275759c73de45ad30c82e65d4c92423729", 13, 66532719112),
]
for name, bits, rev, qrev, count, expected in rows:
    base, packed = "Qwen/" + name, "zjiayu064/" + name + "-BitsMoE-" + bits
    info = metadata(base)
    assert info["sha"] == rev and metadata(packed)["sha"] == qrev
    files = {e["path"]: e["size"] for e in metadata(packed + "/tree/main")}
    shards = [v for k, v in files.items() if k.endswith(".safetensors")]
    assert len(shards) == count and sum(shards) == expected
    print(name, sum(shards), files["model.safetensors.index.json"],
          8 * sum(shards) / info["safetensors"]["total"])
```

A diagnostic assumption that all `P−N` weights survive at 16 bits gives implied routed rates of 2.249, 1.963 and 1.780. The [80B source index](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7/model.safetensors.index.json) includes 1,553 extra tensors named `mtp.*` in addition to the 48-layer decoder. The [quantized 80B index](https://huggingface.co/zjiayu064/Qwen3-Next-80B-A3B-Instruct-BitsMoE-2bit/blob/ddd2061631550fb31b9b0798bf027d3d6cee9d8a/model.safetensors.index.json) has 738,375 entries and **zero** `mtp.*` entries. I checked the top-level prefixes in both raw `weight_map` dictionaries at the linked revisions. Thus the 1.963 figure is invalid as a routed rate. For a matched 80B deployment, strip the unused auxiliary prediction module from both sides or charge it to both. The 80B fixed-revision tree also returned the same 27,000,030,738 weight bytes. For the 30B and 235B rows, the size checks used `tree/main` with separately queried model SHA values. Fixed-revision tree retries for those two were interrupted by connection resets. Use a byte-for-byte copy of the fixed tensors and compare whole shards until the routed ledger is verified. For scale, a 0.10-bit accounting error on the 235B routed weights is 2.84 GB.

### Which baselines set the bar

| Test | What to reproduce | Headroom and limitations |
|---|---|---|
| **30B Base, 80B Instruct, 235B Instruct** | [BitsMoE](https://arxiv.org/pdf/2606.00079), Tables 1–4, Algorithm 1, Apps. A and C.4, Eqs. 73–75. Shared W8 GPTQ bases on the common hidden dimension, per-expert spectral directions at 0/1/2/3/4/6/8/16, groups of 128, FP16 magnitudes and scales. Three global allocation problems split the post-basis budget equally across gate/up/down. | Seven-task means for 30B Base at nominal 2 are 64.29 vs GEMQ 61.49 and FP16 71.61. At 1.6 it gets 54.29. Next-80B Instruct gets 70.70 at 2 and 67.58 at 1.6 vs FP16 73.42. The 235B release needs fresh scoring. Eq. 75 deducts basis codes, while Algorithm 1 also stores indices, scales and magnitudes. |
| **35B or 80B thinking model** | [RTAQ](https://arxiv.org/pdf/2611.37751), Table 1, Apps. C–E, J.2. Routed weights only. Activation-weighted scalar codebooks, BF16 row affine parameters, diagonal Fisher allocation, protected termination experts, codebook GPTQ, affine and scalar output refits. | Qwen3.6-35B-A3B gets 85.81 at logical 2.022 vs MC-MoE 83.07 and BF16 87.85. Next-80B-A3B-Thinking gets 81.03 at 2.016 vs TileQ 78.79 and BF16 82.95. Use the published GSM8K, AIME25/26, GPQA-D and LiveCodeBench protocol, including both GPQA scoring modes. J.2 gives 2.05305 for the 35B after affine parameters, before non-power-of-two packing slack. |
| **30B reasoning and 35B hybrid** | [What to Measure When Allocating Precision](https://arxiv.org/pdf/2612.20436), §§3–5, Table 3, Fig. 6, App. C. Routed-only RTN `{0,1,2,3,4}`, g128, 128 × 2048 DAPO calibration. Freeze teacher selections for projected Fisher, recompute coefficients, refine budget-preserving transfers with true free-routing KL. | On Qwen3-30B-A3B the MATH500 / AMC23 / AIME25 avg@8 mean is 86.40 vs uniform GPTQ 79.09 and FP16 89.82 at nominal 2. At 1.5 it is 84.93. GEMQ **wins** on Qwen3.5-35B-A3B at 2 by 1.28 points. Charge +0.25 per nonpruned weight. At 1.5 joint refinement uses 1,281 KL evaluations and 27.7 H20 GPU-hours. The paper does not pin the Qwen3 checkpoint revision. |
| **30B Instruct-2507** | [SAGE](https://arxiv.org/pdf/2610.14745), Table 1, App. A, Eq. 15. Energy grouping and matrix-specific direction/radius splits in a vector codec. Six-task mean over MMLU-Redux, GSM8K, MATH-500, IFEval, HumanEval+ and BFCL-v3. | SAGE 82.48 vs QTIP 82.31 and BF16 86.51. Its 2.25 payload reaches 2.50 with FP16 g128 radius grids before codebooks and permutation. QTIP is reported at 2.00. Repack and retest QTIP at the full budget. This table alone cannot support a fixed-byte SAGE win. |
| **Large deployment baseline** | [NatScale](https://arxiv.org/pdf/2610.20353), Tables 1–3, 8–9, Apps. D and H. Joint local projection error, smoothed gradients and structural factors with calibrated score contrast. MixedFlowQuant integer/vector candidates, native nonrouted tensors for the primary routed sweep. | Qwen3.8-Flash-Next at 2.5 routed bpw gets KL 0.1941 vs AlphaQ 0.2487, but PPL 4.8344 vs 4.7987. At the separate 78.859 GB whole-model setting it reports KL 0.146297 and 86.543% token agreement. DeepSeek-V4-Flash-0731 at 2.5 routed bpw gets KL 0.3361 vs GEMQ allocation 0.3652. Table 1 keeps method-specific header accounting. |
| **Public fallbacks for actual bytes** | [GSQ-RCO Qwen3.8-Flash-Next release, Files and Results](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/blob/main/README.md). One fixed 28.8 GB n-gram shard, separate BF16 vision projector. | Q2_0 totals 66.4 GB and scores 89.07 vs IQ2_XS 68.0 GB and 89.16 on AIME25, GPQA-D and LiveCodeBench-v6 mean. At 75.8 GB IQ3_XXS reaches 92.57 vs BF16 93.12. Independent rerun needed. The release's 2.4–3.0 rates exclude the n-gram table. |

The BitsMoE task list is HellaSwag, ARC-Easy, MathQA, MMLU, OpenBookQA, WinoGrande and 5-shot GSM8K. Use lm-eval 0.4.9.1, the paper's chat-template rule and its 2048-window, 512-stride WikiText-2 procedure for exact replication. Its FP16 WikiText-2 PPL is 5.51 in Table 2. GEMQ reports 8.71 on its Qwen3 setup. Compare only within a re-run with the same base, tokenizer and window. Do not average across these rows.

## Three candidate methods

These are falsifiable proposals, with numerical thresholds chosen as research decisions. No novelty or quality result is established. Each can be tested by replaying one block at a time. Let `g_te` be the actual coefficient of expert `e` on token `t`, zero if absent. For SwiGLU let `h_te = SiLU(G_e x_t) ⊙ (U_e x_t)`, and `y_t = Σ_e g_te D_e h_te`. Tildes denote a quantized path. Cache a reference output and the inputs produced by the quantized prefix. In comparisons, first keep the expert set fixed, then enable the student router throughout. Use independent documents for fitting, selection and confirmation.

### 1. Select discrete changes by how well the *other* experts can absorb them

Start with the RTAQ recipe or a regular g128 affine solver. Freeze the quantized gate and up matrices. For row `j` of each down matrix with decoded code vector `c_ej`, the only continuous weights are its stored scale and offset. The following equation is exact for row-affine decoding with the chosen routing and hidden states.

```
A_j[t,2e:2e+2] = g̃_te [dot(c_ej, h̃_te), sum(h̃_te)]
r_j = y[:,j] - A_j θ0_j
δ_j = solve(A_jᵀ W A_j + Λ, A_jᵀ W r_j)
θ_j = round_to_storage(θ0_j + δ_j)
```

Use diagonal `W` to give each document equal total influence. `Λ` is a positive ridge in units of column energy with a floor for rare experts. For grouped affine codecs repeat the two columns for each group. Respect the decoder's offset and scale constraints when projecting. If offsets are integer zero points, enumerate the closest legal values with the refitted scale. Re-evaluate after packing.

**The proposed step** evaluates discrete moves after letting downstream scales adapt. For each active expert, shortlist two alternative code vectors for an output row by rerunning damped GPTQ locally or changing the highest-impact code block. Include its three most frequent co-routed partners in the solve. Hold all other outputs constant. For target expert `e`, let `B` be the whitened partner design, `u` the whitened residual from the current fitted model before updating this neighborhood, and `F` the candidate's two whitened columns. Subtract `(F−F_old)θ0_e` from `u` to obtain `v`. Then score the candidate after eliminating the partner changes.

```
P z = z - B solve(BᵀB + Λ_B, Bᵀ z)
a   = solve(Fᵀ P F + Λ_e, Fᵀ P v)
score = vᵀ P v - (Fᵀ P v)ᵀ a
partner_delta = solve(BᵀB + Λ_B, Bᵀ (v - F a))
```

Here `θ0` is reset to the current packed value at each local proposal. Include the no-code-change option with the same refit. Cache the tiny partner factorization. Apply `P` implicitly. Score on one document fold, require the packed correction learned there to reduce error on the other fold, reverse folds and retain only stable choices. Test one deterministic sweep first. Avoid concurrent commits to overlapping neighborhoods. The novelty test concerns conditional code selection. Ridge regression itself is standard.

* **Why it might win.** [RTAQ](https://arxiv.org/pdf/2611.37751) Eq. 13 treats residuals independently. [OptEP](https://arxiv.org/pdf/2610.27123) Eq. 8, Table 2 and App. C already update retained experts layerwise after pruning. On Qwen3-235B, keeping 48 experts for coding improves 48.88 to 53.48 with its Adam update. Here the only admissible changes are packed codes and existing affine slots. ICLR submissions BitMoE, JORA and SAGE-VQ below are close.
* **Decisive controls.** Compare existing RTAQ, per-row independent fitting to the full nonlinear teacher using student inputs, joint affine fitting alone, and identical candidate generation with partners frozen. Add shuffled partners matched by routing frequency. Re-estimate after a change of domain. If cross terms average to zero, independent fitting should win on cost.
* **Go/no-go.** Demand at least 3% lower held-out mixture squared error than the best independent refit in 8 of 12 depth-stratified blocks and then 2% lower token KL on two held-out sources versus joint affine fitting alone. Fail if fold agreement is below 60% among the top proposed changes. These minimum pilot effects still require significance testing.
* **Scale and automation.** A full per-output Gram at 512 experts and 2048 output channels is 8 GiB in FP32 before grouping. Use streamed 32-row panels, neighborhoods of four and sparse token lists. Generate small reference solvers that compare the eliminated loss against an explicit eight-column solve, and verify that each accepted update survives a round trip through the actual packer.

### 2. Turn each existing down-projection offset into a signed recovery direction

For signs `s ∈ {−1,+1}^m` and `S=diag(s)`, replace `U_e ← S U_e` and `D_e ← D_e S`. Leave the gate alone. Since the up branch is linear, the two signs cancel exactly in full precision. In original coordinates a stored down row now represents `α_j (c_j ⊙ s) + μ_j s`. The shared offset direction is selectable **without storing a sign mask** when the physical up and down tensors are both changed. This works with a compatible signed codec, including symmetric codebooks where the sign of each decoded up row can be flipped exactly. For asymmetric grids quantize the transformed weights afresh and measure both sides.

Use the old offset slot to absorb the part of the residual most visible on routed tokens. For a symmetric grid freeze the original-coordinate discrete vectors `C` in the first pass and refit after each sign update.

```
H = columns(g_te h̃_te)
R = columns(g_te D_e h_te) - diag(α) C H
minimize ||R - μ sᵀ H||²
μ = R z / (zᵀ z + λ),   z = Hᵀ s
for coordinate i with proposed sign flip:
    Δz = -2 s_i H[i,:]ᵀ
    accept if 2 <μ zᵀ - R, μ Δzᵀ> + ||μ||² ||Δz||² < 0
refit (α_j, μ_j) by two-column least squares, remap signed codes, repack
```

Initialize with all ones, the sign of the leading routed activation principal component and the sign of the leading right singular vector of `R Hᵀ`. Keep the best held-out result. A group-based extension first permutes hidden neurons in gate/up rows and down columns together, then optimizes the sign vector separately per offset group. This extension requires an actual group-affine decoder. If signed up rows need extra sign bits, reprice or discard that codec.

* **Collision.** [OffQ](https://arxiv.org/pdf/2606.07116) §3.2 maps activation outliers into activation zero points with PCA and a Hadamard rotation. [M-SMoE](https://arxiv.org/pdf/2310.01334) §3 and [LorExperts/BTExperts](https://arxiv.org/pdf/2608.07814) Eqs. 1–2 already use neuron alignment. [GLUQuant](https://arxiv.org/pdf/2612.40315) Tables 1, 3–4 spends explicit bits for private down directions. The test here is whether a signed *weight offset* chosen by actual routed quantization error recovers that effect at unchanged storage.
* **Decisive controls.** Include random signs with equal restarts, ordinary offset refitting, activation PCA signs without residual optimization, and an explicit private rank-one factor funded by tiny code demotions. Compare against rank two plus E8. If the sign search changes only the result of nearest rounding, repeat with full GPTQ feedback and a symmetric codebook.
* **Go/no-go.** Require 5% lower held-out down-output error versus equal-restart random signs in at least half the sampled layers and a 2% end-to-end KL reduction at constant bytes. Stop if an explicit rank-one patch wins after repacking. Large individual columns can dominate a sign-only direction and defeat the proposal.
* **Scale and automation.** Precompute `H Hᵀ` and `R Hᵀ` in expert batches. Once `μ` is fixed, sign updates use only the first matrix and `H Rᵀ μ`. For 512 experts of width 512 the first matrices occupy 512 MiB in FP32 per layer. Automate exact cancellation tests, the asymmetric fallback, side-byte checks and sensitivity to group boundaries. Do not apply this identity across a non-odd activation on the up path, a clamp that breaks odd symmetry or an unadjusted bias.

### 3. Repair a whole MoE layer by changing only its shared packed synthesis basis

[BitsMoE](https://arxiv.org/pdf/2606.00079) Algorithm 2 places a common output projection after summing the expert-specific down factors. Use this point to regress the error of the *entire* layer, including gate/up distortion. A new backend is unnecessary if the updated synthesis basis occupies the old W8 slots. Quantization metadata and all non-basis weights can remain byte-identical.

For each calibration token record `z_t`, the summed decoded input to the shared output basis `B₀`, and `r_t = y_t − B₀ z_t`. Subtract any unchanged shared branch consistently on both sides. Capture two versions, one using the teacher prefix and one the quantized prefix with its own routing. Use the same original output as target. Concatenate the columns with weights `√(1−ρ)` and `√ρ`. Penalize corrections that work only on one view by adding columns `√τ (z_teacher − z_student)` to Z with zero residual target. This extra term penalizes *change in the correction* when the route or input shifts.

```
H = Z Zᵀ + λ I
C = R Zᵀ
B_cont = B₀ + C H⁻¹
B_next = g128_W8_GPTQ(B_cont, H)     # same grouping and storage as original
accept per output row only if validation loss falls after actual pack/decode
```

The last two steps are a completion of squares for `||R − (B−B₀)Z||² + λ||B−B₀||²`. A low-compute variant solves in the top 64 directions of `ZZᵀ` with an isotropic complement. Include the unmodified packed row in the candidate set. An encoder can also estimate the residual cost of a proposed direction-bit change by updating `H,C` in this same regression. That extension is worthwhile only after showing an effect with the frozen expert streams.

* **Collision.** BitsMoE fits bases before the quantized aggregate is available. BitMoE and BOLD-MoE already alternate bases with residual compression. The stronger claim would be that the *existing synthesis matrix on a released checkpoint* can absorb prefix and nonlinear errors while preserving its quantized layout and avoiding route-specific overfit. Rerun with and without the paired-view penalty. Include a standard asymmetric linear reconstruction fit to clean inputs.
* **Go/no-go.** At zero extra model bytes demand ≥3% lower held-out KL on the 30B release and ≥2% on 80B, relative to the best of a single-view basis refit and folded per-expert gains. Require improvement on text and code. If performance comes entirely from ordinary basis refitting, retain that as an implementation improvement and retire the extra method claim.
* **Scale and automation.** At d=4096, two FP32 d-by-d matrices cost 128 MiB per layer. A 235B expert layer alone takes 4.5 GiB in BF16. A naive two-moment pass over 65,536 tokens is roughly 4.4 TFLOPs per view per layer, plus model replay. Stream layers, start with a small token pilot, and never form the full teacher on device solely to solve the regression. Automate basis orientation, scale permutation, packed-row equality, and matching of the unmodified reference to a CPU decoder.



## Additional evidence that can overturn an apparent gain

Each entry below identifies the part of the primary source inspected. Values are paper-reported. Comparisons within a row have more meaning than comparisons across rows.

| Work and locator | Format and result | Implication for a decisive experiment |
|---|---|---|
| [DartMoQP](https://arxiv.org/pdf/2612.18252) §§4–5, Tables 2 and 5, Fig. 5d | Eight neuron slices per expert, DP over 0–4 bits, routed inner-product error with rotated TurboQuant g128. Qwen3-30B-A3B at 1.5 raw bits gets WikiText-2 / C4 PPL 9.62 / 14.98 vs GEMQ 10.91 / 19.50. At 2 it gets 9.27 / 13.60. Metadata adds 0.127 per nonpruned weight for TQ, 0.25 for GPTQ. | Reproduce the slicing and the option to prune in both controls. On Qwen3 the 2, 4 and 8 slice results nearly tie. A codec change is confounded with the GEMQ comparison. |
| [ProQuant](https://arxiv.org/pdf/2610.30779) Tables 1–4 and 6, App. B | GPTQ g128 asymmetric routed choices 0/2/3, 4-bit QKVO, normalized per-expert errors, RMSNorm tuning with inverse router adjustment. Qwen3-30B-A3B-Instruct-2507 scores 74.49 vs 68.46 with 1/2/3 at nominal 2. At 1.5, tuning gives 67.30 vs 64.77 without. | GEMQ beats ProQuant 72.79 vs 72.26 on Table 2's likelihood tasks. Repeat on generation with fixed attention and compare with a prune-capable solver. |
| [Q-Strata](https://arxiv.org/pdf/2608.30564) §§4.1, 4.4, Tables 4 and 13–14 | Rotated 1–4-bit asymmetric GPTQ g128. Within-block assignment and lazy global budget moves scored by model JSD. Qwen3-30B-A3B at 2.00 effective gets WikiText-2 PPL 8.97 vs MxMoE 9.25, at 1.75 gets 10.23 vs 10.48. | The full budget sweep costs 88.7 H100 GPU-hours. Compare to its inner assignment with the same rotation before funding a global pass. |
| [GEMQ](https://arxiv.org/pdf/2605.23078) Tables 1, 5–6 and §4 | Gradient-based global allocation, GPTQ g128, router training on 128 × 2048 WikiText-2. For Mixtral-8×7B at 1.5, the router ablation gives WikiText-2 PPL 9.66 uncorrected, 9.29 with FP router logits, 7.69 fine-tuned. | Restoring teacher routes can be inferior to adapting to quantized experts. At nominal 2, Qwen3 PPL improves 10.97 to 10.34 while seven-task accuracy slips 61.28 to 60.53. |
| [AlphaQ](https://arxiv.org/pdf/2606.04980) §4.1, Tables 4–5 | Calibration-free spectral scoring plus noise, global ILP, 1–4-bit expert linears, 4-bit nonexperts including routers. Actual GPTQ g128 still calibrates. On Mixtral at 2.5, global allocation cuts PPL 5.81 to 5.17 vs block budgets. | Global allocation and different precisions for gate/up/down are established controls. |
| [Colla-Q](https://arxiv.org/pdf/2609.18131) Eq. 8, Tables 1 and 6 | Activation entropy and minimax balancing over expert GPTQ candidates. Mixtral eight-task mean at reported 2.05 bits is 64.0 vs PMQ 63.3. At 1.57 they tie at 54.5. | Require source-robust results at the tightest budget. |
| [RCO](https://arxiv.org/pdf/2605.00649) §4.4, Table 3 | Differentiable budget-constrained selection over a 2–8-bit GPTQ bank. Qwen1.5-MoE-A2.7B at 2.5 with FP16 attention, W2 PPL 7.47 vs MxMoE 7.90 and six-task accuracy 65.6 vs 65.3. Including attention in the search gives 7.40 and 66.0. | Compare equal scopes. The release above uses this allocation idea with a different quantizer. |
| [GSQ](https://arxiv.org/pdf/2604.18556) §4.3, Table 3 | Learn grid assignments and scales using Gumbel-Softmax. Kimi-K2.5 routed weights from native 4.5 to 2.13 bpp. AIME25 falls 95.33 to 93.00, GPQA-D falls 89.29 to 76.57, LiveCodeBench rises 61.37 to 69.37. | Keep a science holdout. The calibration-domain explanation is plausible, its K2.6 follow-up changes the model. |
| [TileQ](https://arxiv.org/pdf/2605.09281) Tables 1, 3–4 and App. B | Cluster both sides of activation-aware low-rank factors into tiles, rotate and encode with GPTQ or GPTVQ. Qwen3-30B W2 vector gets PPL 10.1 vs GPTVQ 11.8. The table reports 0.16 scale and 0.04 rank bits for this setting. | The Qwen1.5-MoE W2 ablation without 2D tiling gets 7.49 vs 7.35 while paying 0.31 vs 0.04 rank bits. Test a funded private-rank control. |
| [KBVQ-MoE](https://arxiv.org/pdf/2602.11184) Tables 8, 11 and 15 | KLT-guided SVD, length-4 VQ and channel moment correction. Qwen3-30B reported 2.08 bits gives PPL 11.87 vs direct VQ 115.30. On Qwen1.5-MoE at W2 the moment ablation gives 11.03 uncorrected, 11.01 mean only, 10.38 variance only and 9.61 both. | Include mean and variance matching before claiming a joint gain. Large baseline collapse warrants a fresh reference. |
| [MiLo](https://arxiv.org/pdf/2504.02658) Tables 3–4, 6 | Calibration-free W3A16 and low-rank compensation. Mixtral PPL 3.9076 at 21.0 GB vs GPTQ 4.7304 at 18.4 GB. With dense rank 512, kurtosis allocation gives 4.1044 vs frequency 4.1698. | Equalize bytes and protect dense layers identically. |
| [GLUQuant](https://arxiv.org/pdf/2612.40315) Tables 1–4 and limitations | BF16 row norms, rotation, nested E8 codes and private rank-2 down basis. DiffusionGemma-26B-A4B GSM8K rises from 75.23 for normalized rotated E8 at 2.011 to 91.99 at 2.023 vs BF16 92.85. OLMoE gate/up overlap is 15.7–19.9× its random null, down 0.97–1.02×. | Only the geometry result transfers directly to that autoregressive model. Accuracy is simulated. The QuIP# comparison omits fine-tuning. |
| [MoEQuant](https://arxiv.org/pdf/2505.03804) Table 3 and [FEED](https://arxiv.org/pdf/2612.29854) Tables 2–3 | Balanced sampling and gate-weighted calibration raise Mixtral W3 GPTQ average 45.03 to 49.75 in MoEQuant. FEED augments real inputs with router-row differences after RMSNorm and selection checks. On its Qwen3-30B W3 test GPTQ gains 47.94 to 53.98, yet GSM8K is only 3.94 vs MoEQuant 10.84. | Equalize real calibration tokens and report added synthetic tokens. Do not assume coverage implies useful information. |
| [VSRAQ](https://arxiv.org/pdf/2606.05688) Tables 2, 4–5 and [route-flip study](https://arxiv.org/pdf/2608.11212) Fig. 2, Tables 2 and 7 | Solar-Open-100B W4A16 route value and ranking loss gives 6.81 PPL vs AutoRound 7.12. In a separate KV4-dominated study margin predicts flips at AUC 0.772 and harmful flips at 0.490. | These are different perturbations from W2 expert quantization. Treat raw routing agreement as a diagnostic. |
| [Task-phase routing study](https://arxiv.org/pdf/2610.20826) §§3.2, 4.3, Tables 4–5 | Qwen3.6-35B calibrated on 30 coding prompts, IQK tiers near 2.7 bpw. KL 0.034321 uniform vs 0.03814–0.03825 by phase score vs 0.037728–0.037808 random placement. | Randomize layer identity with the tier histogram fixed. Check p99 KL and long generation alongside the mean. |

Two additional pieces of negative evidence matter. In NatScale Table 8, joint gate/up/down error scoring at 2.5 routed bpw gives KL 0.194086 vs 0.195639 for separate scoring, but separate scoring has lower PPL and higher top-1. In RTAQ Tables 5–6 the 223 protected termination experts on Qwen3.6 raise LiveCodeBench accuracy only 69.7 to 70.2 at 2.022, despite termination improving 85.2 to 90.1. At 1.63, accuracy jumps 22.7 to 34.6. Measure where the control actually breaks.

## Public implementation details and pending collision checks

* [RTAQ setup](https://github.com/kaist-flexml-lab/RTAQ) uses `PIN_IN_BUDGET=1` to include pins. [Stage 2](https://github.com/kaist-flexml-lab/RTAQ/blob/main/src/stage2_allocate.py) budgets logical levels via log2(K). The [bank, lines 6–13](https://github.com/kaist-flexml-lab/RTAQ/blob/main/src/stage1_bank_io.py#L6-L13) packs two codes per byte. The [correction code](https://github.com/kaist-flexml-lab/RTAQ/blob/main/src/stage3_correct.py#L188-L245) writes BF16 reconstructed projections. These are intermediate and simulation representations. To claim deployment bytes, pack each final K, affine pair and codebook, and recheck logits. Its termination-probe script reads MATH-500 traces. Use a disjoint probe set if MATH-500 is scored.
* [BitsMoE README, Quantization](https://github.com/ntuliuteam/BitsMoE#quantization) provides inference code and checkpoints, lists the end-to-end preprocessing pipeline as unreleased and states noncommercial terms. [GEMQ](https://github.com/jndeng/GEMQ) documents a real-vs-fake quantization test. [ProQuant's cost script](https://github.com/ThrowBug/ProQuant/blob/main/scripts/Qwen3-30B-A3B-Instruct-2507/compute_pop_costs.sh#L8-L21) defaults to 0/1/2/3. Override to 0/2/3. [DartMoQP's entry point](https://github.com/zzningxp/DartMoQ/blob/main/src/run_dartmoq.py#L48-L49) defaults to one slice. Set eight for the main comparison.

**ICLR 2027 submission leads.** These abstracts were read in the [public metadata snapshot](https://github.com/papercopilot/paperlists/blob/c9e8ea38d659b1bac5afd31e1c21d8054ec6d4f9/iclr/iclr2027.json). OpenReview's PDF access challenge prevented checking their full methods. They constrain novelty, but none of the following claims is used as verified experimental evidence.

* [BitMoE](https://openreview.net/forum?id=eTic76nLQW) alternates binary expert factors and a shared factor under mixture reconstruction, then reprices residuals conditional on refits. [SAGE-VQ](https://openreview.net/forum?id=sm22EahEaf) advertises gating-weighted fused output correction. [JORA](https://openreview.net/forum?id=9OnV0BR8Ie) solves small joint systems for retained expert coefficients at runtime. Inspect these before naming any new joint solver.
* [CLASP](https://openreview.net/forum?id=qo5076s7Xg) pools activation subspaces across layers. [MoE-VQ](https://openreview.net/forum?id=f92skggSl2) uses a universal Gaussian codebook, block LDLQ and rank-14 correction. [BOLD-MoE](https://openreview.net/forum?id=wjuv8p0G2J) alternates base fitting and residual compression. [Delta-MoE](https://openreview.net/forum?id=xP0AsDPofp) streams coupled gate/up/down channels from host. Include host bytes in any comparison.
* [ASRA](https://openreview.net/forum?id=fy7cFSDVa6) budgets source-wise degradation against a fixed anchor. [ULMoE](https://openreview.net/forum?id=wcQVK7UR0H) targets compact scale metadata and grouped GEMM. [HEPH](https://openreview.net/forum?id=Mt7JawGQgl) targets native MXFP4 via grid-aligned trellises. [Co-Activation Is Not Collaboration](https://openreview.net/forum?id=4J3ggmwt6k) questions whether pair utility transfers between documents. A random partner control and an independent fold are essential.

## A tractable decision sequence

1. Pin model, calibration hashes, exact tensor scope, prompt templates, sample ordering, decoder, context and loss masks. Compare the untouched packed checkpoint to its dequantized reference. Verify unchanged weights, routes, tied parameters and code ranges. Use a BF16 reference forward plus FP32 accumulators and solves. Benchmark CPU versus the actual Intel device for the small systems before committing to either. NVIDIA timings above are context only.
2. On Qwen3-30B-A3B-Base sample twelve layers across depth. Cache inputs, routed token indices, coefficients and teacher sums for 32K tokens from text, code and reasoning. With balanced routing that gives only 2,048 visits per expert at top-8 of 128, and only 640 on Next-80B at top-10 of 512. Record the actual lower tail, shrink rare-expert estimates, and expand to 128–256K tokens for winners. Avoid storing every expert's output at every token.
3. Have automated workers generate byte and shape checks, verify the small projected solves against brute force, test sign symmetries, and compare candidate predictions against held-out block replay. Cache a unique run ID for each calibration, quantizer and seed. Eliminate variants on calibration-validation splits. Reserve the final benchmarks for frozen recipes.
4. Compare to the strongest *reproduced* control at or below the same full-byte ceiling and calibration compute. Use paired document bootstrap for KL and paired prompt bootstrap for task deltas. Advance a method only if it cuts held-out KL at least 3% on two independent models **and** either gains a point on a predeclared task mean with paired 95% interval above zero or saves ≥5% serialized bytes at a predeclared 0.5-point noninferiority margin. Track task-specific regressions, timeouts, truncation and termination. Report a storage result separately from any claim about kernel speed.

