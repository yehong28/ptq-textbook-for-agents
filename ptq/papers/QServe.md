# QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving

- **PDF**: `ptq/inbox/pdf/QServe.pdf` (19 pages; read via `ptq/inbox/text/QServe.txt`, page-marked; page count confirmed with pypdf)
- **Title on p.1**: "QSERVE: W4A8KV4 QUANTIZATION AND SYSTEM CO-DESIGN FOR EFFICIENT LLM SERVING" - matches filename.
- **Authors (p.1)**: Yujun Lin*, Haotian Tang*, Shang Yang*, Zhekai Zhang, Guangxuan Xiao, Chuang Gan, Song Han (* equal contribution, alphabetical; Lin leads the quantization algorithm, Tang and Yang the GPU kernels and serving system).
- **Affiliations (p.1)**: 1 MIT, 2 UMass Amherst, 3 MIT-IBM Watson AI Lab, 4 NVIDIA.
- **Venue/date (p.1)**: Proceedings of the 8th MLSys Conference, Santa Clara, CA, 2025. arXiv:2405.04532v3 [cs.CL], 1 May 2025.
- **Code**: https://github.com/mit-han-lab/omniserve ; accuracy reproducible with the `deepcompressor` library (A.7, p.18).

## Read coverage

All 19 pages read in full: main text pp.1-15, references pp.15-17, Artifact Appendix A pp.18-19. The only appendix is the artifact appendix (no technical/algorithm appendix exists). Figures were read only through their extracted text; several figure numeric labels are garbled in extraction (flagged below). Nothing marked [FROM MEMORY] except where tagged.

## Core problem

Lower-bit integer quantization does not automatically speed up cloud (large-batch) LLM serving on GPUs. Claims (pp.1-2, 4):
- W4A16 needs INT4->FP16 weight dequantization inside the GEMM main loop; W4A4 with per-group scales needs INT32->FP32 partial-sum dequantization in the main loop. Both run on slow CUDA cores; overhead 20-90% (abstract p.1; Fig.18 p.14 "up to 90%" for Atom-W4A4).
- On A100 one CUDA-core op costs about 50 INT4 tensor-core ops (p.2; p.4: FP32 CUDA core peak is "merely 2%" of INT4 tensor cores).
- Atom W4A4 is 20-25% slower than TRT-LLM W4A16/W8A8 on Llama-2-7B/A100 (p.1). Fig.2b (p.3) Llama-2-7B A100 throughput values 817, 986, 2104, 1474, 1468 tokens/s for the five systems (TRT-FP16, TRT-W4A16, TRT-W8A8, Atom-W4A4, QuaRot-W4A4); bar-to-label mapping is garbled in extraction (2104 is plausibly TRT-W8A8 given the caption, the rest not assignable from text).

Proposal: W4A8KV4 (4-bit weights, 8-bit activations, 4-bit KV cache) via the QoQ algorithm, plus the QServe runtime that makes all GEMMs run on INT8 tensor cores.

Roofline argument (Sec.3.1, p.3; Fig.3): A100 peak FP16/INT8/INT4 tensor core = 312/624/1248 TOPS, DRAM bandwidth 2 TB/s (footnote 1). GEMM computation intensity is about m (batch size) MACs/element in decoding. W4A16 wins for m < 78 (memory bound), W8A8 wins for m > 78 (compute bound); W4A8 dominates both. Attention in decoding is 1 MAC/element, memory bound on KV access, so KV4 gives 2x peak over KV8; attention is >50% of runtime at batch 64 (Fig.2a). Decoding runtime is about 6x prefilling for 1024 in / 512 out tokens.

## Mathematics

### Base quantizer (Eq.2-3, p.3)
$$Q_X=\left\lfloor \frac{X}{s}+z\right\rceil,\quad s=\frac{X_{max}-X_{min}}{q_{max}-q_{min}},\quad z=\left\lfloor q_{min}-\frac{X_{min}}{s}\right\rceil,\qquad \hat X=(Q_X-z)\,s$$
Asymmetric: $q_{max}-q_{min}=2^n-1$. Symmetric: $z=0$, $X_{max}=-X_{min}=\max|X|$, $q_{max}-q_{min}=2^n-2$.

### Progressive group quantization (Sec.4.1, Eq.4-5, p.5)
Level 0, per-channel symmetric INT8 with FP16 scale:
$$\hat W = Q^{(0)}_{W,s8}\cdot s^{(0)}_{fp16},\qquad s^{(0)}_{fp16}\in\mathbb R^{n\times 1}$$
Level 1, per-group asymmetric UINT4 on the INT8 intermediate, with UINT8 integer scale and UINT4 zero point:
$$Q^{(0)}_{W,s8}=(Q_{W,u4}-z_{u4})\cdot s^{(1)}_{u8},\qquad z_{u4},\,s^{(1)}_{u8}\in\mathbb N^{n\times k/g}$$
Inference: dequantize UINT4 -> INT8 by Eq.5 (integer only), then run a W8A8 per-channel INT8 GEMM; the FP16 scale goes to the epilogue.

Contrast with VSQuant / QLoRA DoubleQuant / DGQ (Eq.6, p.6): those quantize weights to 4 bits per group first, then quantize the FP group scales, $\hat W=Q_{W,s4}\cdot s_{fp16}$, $\hat s_{fp16}=s^{(1)}_{u8}s^{(0)}_{fp16}$; the group scale then does not reproduce an 8-bit weight tensor.

### Protective range derivation (p.5)
Overflow example: a group of INT8 weights in $[-113,120]$ gives $s=\lfloor 233/15\rceil=16$, $z=\lfloor 113/16\rceil=7$; 120 -> $\lfloor 120/16+7\rceil=15$ -> dequant $(15-7)\cdot 16=128>127$. Saturating arithmetic would fix it but costs up to 67% of throughput.

Rounding error bound: $\hat q_{s8}=\lfloor q_{s8}/s_{u8}\rceil s_{u8}\le q_{s8}+\tfrac12 s_{u8}$, and
$$s_{u8}=\frac{q_{s8,max}-q_{s8,min}}{q_{u4,max}-q_{u4,min}}\le\frac{127-(-128)}{15}=17$$
so $\hat q_{s8}\le127$ requires $q_{s8}\le127-\tfrac12 s_{u8}$. The paper prints "$q_{s8}\le 119.5$" and adopts the range $[-119,119]$.
**Reader note**: $127-\tfrac12\cdot17=118.5$, not 119.5, so the printed step is arithmetically off by one. The chosen range is still self-consistent: with $[-119,119]$ the group scale is at most $\lfloor 238/15\rceil=16$, error at most 8, and $119+8=127$. The paper does not make this fixed-point argument explicit.

Worked example in Fig.6 (p.5): $s^{(0)}=|8.10|/119=0.07$; $q^{(0)}=\lfloor -0.20/0.07\rceil=-3$; group range $[-16,15]$ -> $s^{(1)}=\lfloor(15-(-16))/15\rceil=2$, $z=\lfloor 16/2\rceil=8$; $q=\lfloor -3/2+8\rceil=7$; dequant $(7-8)\cdot 2=-2$.

### SmoothAttention (Sec.4.2, Eq.7-9, p.6)
Observation (Fig.7): Values have no significant outlier pattern; post-RoPE Keys have fixed outlier channels per head, about 10x larger than typical values. Since queries are not quantized, scale keys down and queries up:
$$Z=(Q\Lambda)\,(K\Lambda^{-1})^T,\quad \Lambda=\mathrm{diag}(\lambda),\quad \lambda_i=\max(|K_i|)^{\alpha},\ \alpha=0.5$$
RoPE pairs channel $i$ with $i+D/2$ within each head, so commutativity with RoPE requires
$$\lambda_i=\lambda_{i+D/2}=\max\big(\max|K_i|,\ \max|K_{i+D/2}|\big)^{\alpha}$$
Fused offline: $W_Q\leftarrow\Lambda W_Q$, $W_K\leftarrow\Lambda^{-1}W_K$. No migration-strength search needed (unlike SmoothQuant) because only one side is quantized.

### Other QoQ components (Sec.4.3, pp.6-7)
- **Block input module rotation** (Fig.8): rotate block inputs (inputs to QKV proj, FFN up_proj) by scaled Hadamard $Q$, $QQ^T=I$; $W_0^{rot}=Q^TW_0$ in the previous block's output module, $W_1^{rot}=W_1Q$. Inspired by QuaRot and QuIP.
- **Block output module smoothing** (Fig.9): SmoothQuant-style diagonal $\Lambda$ on intermediate activations feeding out_proj / FFN down_proj, absorbed as $W_0^{smooth}=\Lambda^TW_0$, $W_1^{smooth}=W_1\Lambda^{-T}$. Finding: migration strength $\alpha$ should be near 0 here (factor determined mostly by weights); using the same strength as for input modules worsens Llama-2-7B WikiText-2 perplexity by as much as 0.05.
- **Activation-aware channel reordering** (Fig.10): salience = $\max|X|$ per input channel; argsort and permute input channels so channels of similar salience share a quantization group. Replaces Atom's mixed precision.
- **Weight clipping**: grid search clip ratio $\alpha$ minimizing layer-output MSE $\|XW^T-XQ(W^T;\alpha)\|$ for all linears except q_proj and k_proj, which use block-output MSE (Eq.10): $\arg\min_\alpha\|\mathrm{Block}(X;W)-\mathrm{Block}(X;Q(W;\alpha))\|$.

### Subtraction-after-multiplication (Sec.5.2.2, Eq.11-13, p.9)
Per-channel W4A8: $O=\hat X\hat W=(Q_X\odot S_X)((Q_W-Z_W)\odot S_W)$. With $ZS_W=Z_W\odot S_W$:
$$O=(Q_XQ_W)\odot(s_W\times s_X)-(Q_X\odot S_X)\,ZS_W$$
First term is a W8A8-style GEMM with epilogue outer-product scaling. For the second term the paper **replaces $\hat X$ by the unquantized $X$** and uses $X(ZS_W)=t_X\times(z_W\odot s_W)$ with $t_X=X\mathbf 1_k$ (per-token sum over input channels), also fused in the epilogue; $t_X$ is precomputed in the preceding memory-bound kernel. Note this substitution is an approximation of the quantized-activation product (not discussed as such).

Per-group W4A8 (Sec.5.2.3, pp.9-10): zero points are per group so they cannot move to the epilogue; level-2 dequant needs an INT8 multiply plus a subtract. `vadd4` gives 4-way INT8 add in one INT32 ALU op; there is no 4-way INT8 multiply, so it is simulated by one INT32 multiply with the scale zero-padded by 24 MSBs. That is valid only if no per-byte product overflows INT8, which the protective range guarantees for the multiply-then-subtract order (Fig.14).

## Algorithm (pseudocode, reconstructed from Sec.4, 5.1, 6.1)

```
QoQ(model, calib):
  # equivalent transforms, fused offline
  for each block:
    rotate block input activations with scaled Hadamard Q;
      fuse Q into previous block's output modules, Q^T into this block's input modules
    smooth block-intermediate activations (out_proj, down_proj inputs) with diag Lambda, alpha ~ 0
    SmoothAttention: lambda_i = lambda_{i+D/2} = max(max|K_i|, max|K_{i+D/2}|)^0.5
      W_Q <- Lambda W_Q ; W_K <- Lambda^{-1} W_K
  # weight quantization
  for each linear W:
    reorder input channels by argsort(max|X|)            # activation-aware reordering
    grid-search clip ratio alpha:
       objective = layer output MSE, or block output MSE for q_proj / k_proj
    level 0: per-output-channel symmetric INT8, range [-119,119], FP16 scale s0
    if g128:
      level 1: per-group(128) asymmetric UINT4 on the INT8 tensor, UINT8 scale s1, UINT4 zero z
    else: per-channel asymmetric UINT4 (no level-1 scales)
  # runtime
  activations: per-token symmetric INT8 (dynamic), fused into preceding norm/activation kernel;
               separate quant node before attention out_proj
  KV cache: per-head asymmetric INT4, dynamic; FP16 scale and zero point stored per head in each KV page
  attention itself computed in FP16 on CUDA cores; each block is FP16-in / FP16-out
```

## Empirical numbers

### Table 2 (p.11): WikiText2 perplexity, sequence length 2048
Columns: Llama-3-8B | Llama-2-7B, 13B, 70B | Llama-7B, 13B, 30B | Mistral-7B | Mixtral-8x7B | Yi-34B

| Precision | Algorithm | L3-8B | L2-7B | L2-13B | L2-70B | L-7B | L-13B | L-30B | Mistral-7B | Mixtral | Yi-34B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FP16 | - | 6.14 | 5.47 | 4.88 | 3.32 | 5.68 | 5.09 | 4.10 | 5.25 | 3.84 | 4.60 |
| W8A8 | SmoothQuant | 6.28 | 5.54 | 4.95 | 3.36 | 5.73 | 5.13 | 4.23 | 5.29 | 3.89 | 4.69 |
| W4A16 g128 | GPTQ-R | 6.56 | 5.63 | 4.99 | 3.43 | 5.83 | 5.20 | 4.22 | 5.39 | 4.08 | 4.68 |
| W4A16 g128 | AWQ | 6.54 | 5.60 | 4.97 | 3.41 | 5.78 | 5.19 | 4.21 | 5.37 | 4.02 | 4.67 |
| W4A4 | QuaRot (row 1) | 8.20 | 6.10 | 5.40 | 3.79 | 6.26 | 5.55 | 4.60 | 5.71 | NaN | NaN |
| W4A4 | QuaRot (row 2) | 8.33 | 6.19 | 5.45 | 3.83 | 6.34 | 5.58 | 4.64 | 5.77 | NaN | NaN |
| W4A4 g128 | QuaRot† (row 1) | 7.32 | 5.93 | 5.26 | 3.61 | 6.06 | 5.40 | 4.44 | 5.54 | NaN | NaN |
| W4A4 g128 | QuaRot† (row 2) | 7.51 | 6.00 | 5.31 | 3.64 | 6.13 | 5.43 | 4.48 | 5.58 | NaN | NaN |
| W4A4 g128 | Atom† (row 1) | 7.57 | 6.03 | 5.27 | 3.69 | 6.16 | 5.46 | 4.55 | 5.66 | 4.42 | 4.92 |
| W4A4 g128 | Atom† (row 2) | 7.76 | 6.12 | 5.31 | 3.73 | 6.25 | 5.52 | 4.61 | 5.76 | 4.48 | 4.97 |
| W4A8KV4 | RTN | 9.50 | 6.51 | 5.40 | 3.90 | 6.51 | 5.71 | 4.91 | 6.18 | 5.02 | 6.52 |
| W4A8KV4 | AWQ | 7.90 | 6.28 | 5.25 | 3.68 | 6.33 | 5.59 | 4.61 | 5.92 | 4.58 | 5.26 |
| W4A8KV4 | QoQ | 6.81 | 5.75 | 5.11 | 3.50 | 5.92 | 5.27 | 4.31 | 5.44 | 4.17 | 4.73 |
| W4A8KV4 g128 | RTN | 7.25 | 5.99 | 5.19 | 3.70 | 6.23 | 5.46 | 4.56 | 5.59 | 4.39 | 5.49 |
| W4A8KV4 g128 | AWQ | 6.94 | 5.83 | 5.12 | 3.51 | 5.93 | 5.36 | 4.39 | 5.50 | 4.23 | 4.78 |
| W4A8KV4 g128 | QoQ | 6.70 | 5.67 | 5.06 | 3.46 | 5.88 | 5.23 | 4.27 | 5.41 | 4.13 | 4.73 |

Footnotes: "Grayed results use Wikitext2 as calibration dataset"; † QuaRot and Atom apply group quantization to activations as well. For each QuaRot/Atom pair, one row is Pile-calibrated and one is WikiText2-calibrated (gray); **the gray shading is lost in text extraction, so which row is which cannot be determined from the text** (check the PDF rendering). NaN = unsupported model/setting.

Text claims (p.12): on Llama-2-7B QoQ adds up to 0.16 perplexity vs W8A8 SmoothQuant and W4A16 AWQ; up to 0.49 improvement vs W4A4 QuaRot.

### Table 3 (p.12): zero-shot accuracy, Llama-2, sequence length 2048 (PQ / ARC-e / ARC-c / HS / WG / Avg)

| Size | Precision | Method | PQ | ARC-e | ARC-c | HS | WG | Avg |
|---|---|---|---|---|---|---|---|---|
| 7B | FP16 | - | 79.05 | 74.58 | 46.25 | 76.05 | 68.98 | 68.98 |
| 7B | W4A4 | QuaRot | 76.77 | 69.87 | 40.87 | 72.16 | 63.77 | 64.69 |
| 7B | W4A4 g128 | Atom | 75.14 | 52.99 | 38.40 | 69.37 | 62.75 | 59.73 |
| 7B | W4A8KV4 | QoQ | 78.07 | 73.11 | 45.05 | 74.12 | 67.48 | 67.57 |
| 7B | W4A8KV4 g128 | QoQ | 78.07 | 73.32 | 44.80 | 74.98 | 68.59 | 67.95 |
| 13B | FP16 | - | 80.52 | 77.44 | 49.06 | 79.38 | 72.22 | 71.72 |
| 13B | W4A4 | QuaRot | 78.89 | 72.98 | 46.59 | 76.37 | 70.24 | 69.01 |
| 13B | W4A4 g128 | Atom | 76.50 | 57.49 | 42.32 | 73.84 | 67.40 | 63.51 |
| 13B | W4A8KV4 | QoQ | 79.71 | 75.97 | 48.38 | 77.80 | 70.96 | 70.56 |
| 13B | W4A8KV4 g128 | QoQ | 79.43 | 77.06 | 48.81 | 78.35 | 70.48 | 70.83 |
| 70B | FP16 | - | 82.70 | 81.02 | 57.34 | 83.82 | 77.98 | 76.57 |
| 70B | W4A4 | QuaRot | 82.43 | 80.43 | 56.23 | 81.82 | 76.24 | 75.43 |
| 70B | W4A4 g128 | Atom | 79.92 | 58.25 | 46.08 | 79.06 | 74.27 | 67.52 |
| 70B | W4A8KV4 | QoQ | 82.64 | 79.80 | 56.83 | 82.78 | 77.51 | 75.91 |
| 70B | W4A8KV4 g128 | QoQ | 82.92 | 80.93 | 56.40 | 83.28 | 78.45 | 76.40 |

Footnote: MX-FP4 W4A4 on Llama-7B drops ARC-e 72.9 -> 63.7 and ARC-c 44.7 -> 35.5 (Rouhani et al., 2023).
Text (p.12): QoQ is 4.82% above QuaRot on WinoGrande (7B: 68.59 vs 63.77); accuracy loss vs FP16 stated as 1.03%, 0.89%, 0.40% for 7B/13B/70B. **Reader check**: table averages give 1.03 (7B g128), 0.89 (13B g128), but 70B gives 76.57-76.40 = 0.17 (g128) or 0.66 (per-channel); the stated 0.40 does not match the table.

### Table 5 (p.13): LongBench, Llama-3.1-8B-Instruct, QoQ W4A8KV4 g128

| | DuReader | GovReport | HotpotQA | MultiNews | Musique | QMSum | SamSum | TriviaQA | TREC | MultiFieldQA-En | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | 35.07 | 34.54 | 16.68 | 26.84 | 11.68 | 23.48 | 43.50 | 91.65 | 72.50 | 29.22 | 38.52 |
| QoQ | 35.45 | 34.09 | 17.46 | 26.73 | 12.05 | 23.45 | 44.42 | 91.45 | 71.00 | 27.65 | 38.38 |

### Table 4 (p.13): absolute throughput, tokens/s (1024 input / 512 output; max achievable under the same memory budget: 80GB A100, 48GB L40S)
Columns: Llama-3-8B, Llama-2-7B, Mistral-7B, Llama-2-13B, LLaMA-30B, Yi-34B, Llama-2-70B, Qwen1.5-72B

| Device | System | L3-8B | L2-7B | Mistral-7B | L2-13B | L-30B | Yi-34B | L2-70B | Qwen-72B |
|---|---|---|---|---|---|---|---|---|---|
| L40S | TRT-LLM-FP16 | 1326 | 444 | 1566 | 92 | OOM | OOM | OOM | OOM |
| L40S | TRT-LLM-W4A16 | 1431 | 681 | 1457 | 368 | 148 | 313 | 119 | 17 |
| L40S | TRT-LLM-W8A8 | 2634 | 1271 | 2569 | 440 | 123 | 364 | OOM | OOM |
| L40S | QServe | 3656 | 2394 | 3774 | 1327 | 504 | 869 | 286 | 59 |
| L40S | Speedup* | 1.39x | 1.88x | 1.47x | 3.02x | 3.41x | 2.39x | 2.40x | 3.47x |
| A100 | TRT-LLM-FP16 | 2503 | 1549 | 2371 | 488 | 80 | 145 | OOM | OOM |
| A100 | TRT-LLM-W4A16 | 2370 | 1549 | 2403 | 871 | 352 | 569 | 358 | 143 |
| A100 | TRT-LLM-W8A8 | 2396 | 2334 | 2427 | 1277 | 361 | 649 | 234 | 53 |
| A100 | QServe | 3005 | 2908 | 2970 | 1741 | 749 | 797 | 419 | 340 |
| A100 | Speedup* | 1.20x | 1.25x | 1.22x | 1.36x | 2.07x | 1.23x | 1.17x | 2.38x |

*Speedup over the best TRT-LLM precision. QServe uses per-channel quantization on A100 and per-group (g128) on L40S, "because L40S has stronger CUDA cores for dequantization" (p.12). So the throughput and the best-accuracy rows in Table 2 are not the same configuration on A100.
- Fig.15 (p.11): geomean speedup 2.36x on L40S, 1.68x on A100 vs TRT-LLM v0.9.0 (caption). Per-bar normalized values in the figure are garbled in extraction; use Table 4.
- Fig.1 (p.1): QServe on L40S ($8K) beats TRT-LLM on A100 ($25K), "save GPU cost by 3x".
- Atom/QuaRot: QServe is 2.5-2.9x faster on A100 (p.2); on L40S 10% faster than Atom on Llama-2-7B (p.13).

### Table 1 (p.10): KV attention kernel latency (device per text: A100; caption also mentions L40S)

| Seq len | 8-bit KV | 4-bit KV naive | 4-bit KV ours |
|---|---|---|---|
| 128 | 0.09 ms | 0.10 ms (0.87x) | 0.07 ms (1.29x) |
| 256 | 0.14 ms | 0.16 ms (0.86x) | 0.11 ms (1.32x) |
| 512 | 0.23 ms | 0.27 ms (0.87x) | 0.16 ms (1.44x) |
| 1024 | 0.42 ms | 0.48 ms (0.88x) | 0.28 ms (1.49x) |
| 1536 | 0.62 ms | 0.69 ms (0.90x) | 0.41 ms (1.51x) |

Naive KV4 is 1.7x faster on L40S but 1.1-1.2x slower on A100. Cause: naive INT4 KV dequant needs 5 ALU ops per element while the A100 FP32 CUDA-core roofline turning point is 9.8 Ops/Byte, so the fused KV4 attention kernel becomes compute bound (p.10). Fix: FP32 -> FP16 ops, bit tricks (Kim et al., 2022) cutting dequant to 2 ops/element, simpler control flow, prefetching scales/zeros. Breakdown for 64x1024 on A100 (p.14): 0.48 ms -> 0.44 ms (bit tricks) -> -0.05 ms (control flow) -> -0.03 ms each for QK and SV in FP16 -> 0.28 ms with async prefetch.

### Fig.16 ablation (p.14; narrative p.13), Llama-2-7B, L40S, 64 requests of 1024 in / 512 out
Perplexity labels in the extracted figure: 6.19, 6.12, 5.67, 5.70, 5.75, 5.80, 5.66, 5.82, 6.00, 5.58. Mapping below is **inferred** by matching the listed order (bottom-up) to the text deltas; it is consistent with Table 2 (QoQ g128 = 5.67, Atom 6.12, QuaRot 6.19):

| Step | WikiText2 ppl | Text delta (p.13) |
|---|---|---|
| RTN W8A8KV8 | 5.58 | start |
| + 4-bit weights (W4A8KV8) | 6.00 | 1.12x speed, -3.5GB memory |
| + block rotation and smoothing | 5.82 | -0.18 |
| + block-MSE weight clip | 5.66 | -0.16 ("comparable to W4A16") |
| + 4-bit KV (W4A8KV4) | 5.80 | +0.14; 1.47x throughput, KV memory halved |
| + SmoothAttention | 5.75 | -0.05 |
| + progressive group quant | 5.70 | "-0.04" in text (labels give 0.05) |
| + activation-aware reorder | 5.67 | -0.03 |
| Atom W4A4KV4 | 6.12 | |
| QuaRot W4A4KV4 | 6.19 | |

Throughput labels in the figure (1367, 1538, 2254, 2190, 1732, 688 tokens/s) cannot be assigned to bars from the extracted text.

### Other
- Fig.17 (p.14): same-batch comparison on L40S; Llama-2-7B 1.88x = 1.45x same-batch x 1.3x larger batch; Llama-2-13B both factors matter equally (1.7x). Per-bar values garbled.
- Fig.18 (p.14): dequantization overhead; QServe W4A8 comparable to TRT-LLM W4A16 but with 2x throughput from INT8 tensor cores.
- QServe per-group W4A8 GEMM is 1.5x faster than W8A8 cuBLAS GEMM; DGQ's W4A8 is slower than cuBLAS W8A8 because dequant is a separate kernel (p.6).
- Table 6 (p.18, artifact reference, A100): TRT-LLM W8A8KV8 vs QServe tokens/s: Llama-3-8B 2387.55 / 2980.69; Llama-2-7B 2339.97 / 2860.01; Mistral-7B 2427.64 / 3031.93.

## Calibration setup and sensitivity

- **QoQ's own calibration dataset, number of samples and calibration sequence length are not stated anywhere in the PDF.** Only evaluation sequence length (2048) is given.
- For baselines: QuaRot and Atom were "mainly evaluated using Pile validation dataset as calibration dataset", with WikiText2-calibrated results also reported in gray (p.12). [FROM MEMORY] the released deepcompressor configs use Pile validation samples for QoQ; not verifiable from this PDF.
- **Calibration-sensitivity evidence** (Table 2): the paired QuaRot/Atom rows differ only in calibration set. Gap between the two rows on Llama-2-7B: QuaRot W4A4 6.10 vs 6.19 (0.09), QuaRot g128 5.93 vs 6.00 (0.07), Atom g128 6.03 vs 6.12 (0.09); on Llama-3-8B: 8.20 vs 8.33 (0.13), 7.32 vs 7.51 (0.19), 7.57 vs 7.76 (0.19). So calibrating on the eval distribution vs Pile is worth roughly 0.07-0.19 ppl at W4A4, larger on Llama-3-8B. Which row is which is not recoverable from text (presumably the lower one is WikiText2-calibrated; unverified).
- No sweep over sample count, sequence length, or seeds. No variance reported.

## 2 / 3 / 4 bits

- **No 2-bit or 3-bit results.** The paper is exclusively 4-bit weights; the bit-width axis explored is activation (A4 vs A8 vs A16) and KV (KV4 vs KV8).
- 4-bit comparisons available: W4A16 g128 (GPTQ-R, AWQ) vs W4A8KV4 (per-channel and g128) vs W4A4 (QuaRot, Atom). Llama-2-7B: AWQ W4A16 5.60, QoQ W4A8KV4 g128 5.67, QoQ per-channel 5.75, QuaRot W4A4 6.10/6.19.
- Group vs per-channel at 4 bits matters much more for weak methods and for Llama-3-8B: RTN 9.50 -> 7.25, AWQ 7.90 -> 6.94, QoQ 6.81 -> 6.70 (Table 2). Llama-3-8B is consistently the most quantization-sensitive model in the table (QuaRot W4A4 8.20 vs FP16 6.14).
- QuaRot's reported 0.2 ppl degradation going from per-group to per-channel is cited as motivation (p.2).

## Cross-layer / cross-block error

- The only explicit cross-layer objective: clip-ratio search for q_proj and k_proj minimizes **block output MSE** (Eq.10) instead of layer output MSE; this step gives -0.16 ppl in the ablation (Fig.16), though the ablation label "Block-MSE-based Weight Clip" covers clipping as a whole, so the block-vs-layer contribution is not isolated.
- Rationale is not spelled out; implicitly q/k outputs pass through softmax so layer MSE is a poor proxy.
- Rotation and smoothing are cross-module equivalent transforms (fused into the previous block's output module), not error-compensation.
- No analysis of error accumulation across blocks, no sequential-vs-parallel calibration discussion, no statement on whether quantized or FP inputs feed each block during calibration.
- System-side design decision relevant to propagation: every block is FP16-in / FP16-out and attention arithmetic is FP16, so integer error does not accumulate through the residual stream in integer form (Fig.11, p.8).

## Compute cost

- Quantization (calibration) time and memory: **not reported**.
- Artifact (p.18): about 512G disk; about 1 hour to pull images; about 1 hour for QServe efficiency benchmarks; 2-4 GPU hours for TRT-LLM benchmarks. Accuracy evaluation omitted from the artifact.
- Environment: PyTorch 2.2.0, CUDA 12.2; baselines TensorRT-LLM v0.9.0, QuaRot/Atom main as of April 18, 2024; paged attention on for all but QuaRot (p.11).

## Hidden assumptions and implementation tricks

- INT8 symmetric range is [-119,119], not [-127,127]: about 6% of the 8-bit range is sacrificed for overflow-free integer dequantization.
- Level-1 scale is an unsigned 8-bit **integer** and zero point is 4-bit; group quantization is done on integers, not on FP weights.
- Zero-point term uses unquantized $X$ row sums $t_X$ (Eq.13), computed in the preceding kernel.
- Activation quantization is dynamic per-token; KV quantization is dynamic per-head with scales stored in the KV page (TRT-LLM uses static per-tensor KV8).
- Queries are never quantized; attention is FP16 on CUDA cores. "A8" therefore only applies to GEMM inputs.
- Compute-aware weight reorder (Sec.5.2.1, Fig.12): `ldmatrix` breaks when storage (4-bit) and compute (8-bit) types differ; weights (and zeros, scales) are stored offline in the order threads consume them, in 32x32 tiles, giving 128-bit/thread loads. Pointer arithmetic on CUDA cores is 32x lower throughput than INT8 tensor cores on A100.
- Weight unpacking: every 32 UINT4 weights interleaved as w0,w16,w1,w17,... so UINT4->UINT8 takes three logical ops (Fig.13, p.9).
- Activation-aware channel reordering (accuracy) and compute-aware weight reordering (speed) are two different permutations; interaction is not discussed.
- SmoothAttention constraint $\lambda_i=\lambda_{i+D/2}$ assumes the RoPE pairing layout of channel i with i+D/2.
- Different quantization granularity per GPU (per-channel on A100, g128 on L40S) in the headline throughput numbers.
- GEMM extras (p.10): multi-stage software pipelining, async memory copy, swizzled L1 shared memory, permuted partition for L2 reuse, split-k for small m.

## Appendix findings

Only an artifact appendix exists (pp.18-19). Relevant: accuracy reproduction is delegated to `deepcompressor`; artifact models are Llama-3-8B, Llama-2-7B, Mistral-7B, Llama-2-13B; DOI 10.5281/zenodo.14991385; Table 6 reference throughputs (above). No additional accuracy results, hyperparameters, or calibration details.

## Contradictions with other work stated in the paper

- vs **SmoothQuant**: for block output modules the migration strength should be near 0 (weight-determined), "very different from the observations in SmoothQuant"; SmoothQuant also does not smooth block intermediates (p.7).
- vs **Atom / QuaRot (W4A4)**: theoretical 2x of INT4 tensor cores is not realized on Ampere/Hopper; both are slower than TRT-LLM FP16 in practice (Fig.2b, p.4). QuaRot's online Hadamard in attention makes KV4 speedup hard (p.10).
- vs **DGQ / VSQuant / DoubleQuant**: their two-level scheme quantizes scales, not weights progressively; DGQ's W4A8 is slower than cuBLAS W8A8 (p.6).
- vs **Atom's mixed precision** for salient channels: replaced by reordering into groups (p.7).
- vs the common assumption that lower bits are faster: "reducing bit precision not necessarily speeds up LLM inference" (p.2).

## Internal inconsistencies noticed

- "seven widely-used LLMs" (p.2) vs "six of the eight models tested" (p.2) vs "five of seven models under 34B" (p.13); Table 4 has eight models.
- Sec.5.3 cites "the roofline model in Figure 5"; the roofline is Figure 3.
- Naive KV4 on A100: "1.2x slowdown" in text vs 0.86-0.90x in Table 1 (about 1.11-1.16x slower); final KV4 gain quoted as 1.5x (p.10) and 1.7x (p.14, 0.48 -> 0.28 ms, i.e. relative to naive KV4).
- Protective range bound printed as 119.5 where the stated formula gives 118.5 (see above).
- 70B zero-shot loss "0.40%" does not match Table 3.
- First paragraph of Sec.3 (p.3) duplicates the last paragraph of Sec.2.2.
- Progressive group quant ablation: text 0.04, figure labels 5.75 -> 5.70.

## Limitations and open questions

- No 2/3-bit weights; no evidence the progressive scheme extends below 4 bits (level-1 scale bound $255/(2^b-1)$ would grow, forcing a tighter protective range).
- QoQ calibration data/sample count/seq length unreported; no calibration-size or seed sensitivity; no variance.
- Individual contribution of block-output MSE vs layer-output MSE for q/k clipping not isolated.
- Approximation in Eq.13 (unquantized $X$ in the zero-point term) is not quantified.
- Accuracy is perplexity, five zero-shot tasks, and one LongBench model; no generation-quality or instruct benchmarks beyond Table 5.
- Hardware-specific: conclusions tied to A100/L40S tensor-core vs CUDA-core ratios; the paper says W4A4 gains cannot be realized on Ampere and Hopper, no data on newer architectures.
- Baseline system versions are fixed at April 2024.
- Quantization-time cost unreported.
