# AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration

- **PDF**: `ptq/inbox/pdf/AWQ.pdf` (title on p.1 matches the filename)
- **Authors (p.1)**: Ji Lin*, Jiaming Tang*, Haotian Tang†, Shang Yang†, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, Song Han (* algorithm co-lead, † system co-lead)
- **Affiliations (p.1)**: MIT; Shanghai Jiao Tong University; NVIDIA; Tsinghua University; MIT-IBM Watson AI Lab; UMass Amherst
- **Venue (p.1)**: Proceedings of the 7th MLSys Conference, Santa Clara, 2024, "Best Paper Award"
- **arXiv stamp (p.1)**: arXiv:2306.00978v6 [cs.CL], 25 Apr 2026
- **Code (p.1)**: https://github.com/mit-han-lab/llm-awq

## Read coverage

- 15 pages total. Pages 1-11 (all main text, Sections 1-6, Tables 1-10, Figures 1-10 captions) read in full. Pages 11-15 are references, skimmed.
- **This version has no appendix.** Nothing after the references.
- Read from pypdf text extraction, not from rendered pages. Figures were seen only as captions plus stray axis/bar labels. Bar values in Figures 5, 9, 10 and the curve in Figure 8(a) are not reliably attributable from the extraction; I quote only what the prose or caption states.
- Anything marked [FROM MEMORY] is not in the PDF text.

## Core problem

Low-bit weight-only PTQ (W3/W4, A16) of LLMs for on-device inference. QAT is too costly; RTN degrades at low bits; GPTQ's reconstruction "may overfit the calibration set" and distort out-of-distribution behaviour (p.2). Keeping salient weights in FP16 works but mixed precision is hardware-unfriendly (Sec. 3.1, p.3). AWQ gets the same protection with a uniform integer format by per-input-channel scaling chosen from activation statistics, with no backpropagation and no regression.

## Mathematics

Quantizer (Eq. 1, p.4), for a weight group $\mathbf{w}$ and $N$ bits:

$$Q(\mathbf{w}) = \Delta \cdot \mathrm{Round}\!\left(\frac{\mathbf{w}}{\Delta}\right), \qquad \Delta = \frac{\max(|\mathbf{w}|)}{2^{N-1}}$$

Scale one element $w$ by $s>1$ and the matching input by $1/s$ (Eq. 2, p.4):

$$Q(w\cdot s)\cdot\frac{x}{s} = \Delta' \cdot \mathrm{Round}\!\left(\frac{ws}{\Delta'}\right)\cdot x \cdot \frac{1}{s}$$

Three empirical assumptions (p.4):
1. $\mathrm{RoundErr}(\cdot)$ is roughly uniform on $[0, 0.5]$, mean $\approx 0.25$, and does not change with $s$.
2. Scaling a single element usually does not change the group maximum, so $\Delta' \approx \Delta$.
3. $\Delta$ and $x$ are FP16, hence exact.

Errors (Eq. 3, p.4):

$$\mathrm{Err}(Q(w)x) = \Delta\cdot\mathrm{RoundErr}\!\left(\frac{w}{\Delta}\right)\cdot x$$
$$\mathrm{Err}\!\left(Q(ws)\tfrac{x}{s}\right) = \Delta'\cdot\mathrm{RoundErr}\!\left(\frac{ws}{\Delta'}\right)\cdot x\cdot\frac{1}{s}$$

Dividing, with assumption 1 cancelling the RoundErr terms:

$$\frac{\mathrm{Err}'}{\mathrm{Err}} = \frac{\Delta'}{\Delta}\cdot\frac{1}{s}$$

So the salient channel's error falls by about $1/s$ when $\Delta'\approx\Delta$. The cost: every non-scaled weight in a group whose maximum grew has its error multiplied by $\Delta'/\Delta > 1$. That trade-off is why $s$ cannot be pushed arbitrarily (Table 2).

Layer-wise objective (Eq. 4, p.5):

$$\mathbf{s}^* = \arg\min_{\mathbf{s}} \mathcal{L}(\mathbf{s}), \qquad \mathcal{L}(\mathbf{s}) = \left\| Q\big(\mathbf{W}\cdot\mathrm{diag}(\mathbf{s})\big)\,\big(\mathrm{diag}(\mathbf{s})^{-1}\cdot\mathbf{X}\big) - \mathbf{W}\mathbf{X} \right\|$$

$\mathbf{s}$ is per input channel; $\mathrm{diag}(\mathbf{s})^{-1}$ is fused into the previous operator. $Q$ is non-differentiable; the authors say STE-style approximate gradients "still suffers from unstable convergence" (p.5), so the search space is collapsed to one scalar (Eq. 5, p.5):

$$\mathbf{s} = \mathbf{s_X}^{\alpha}, \qquad \alpha^* = \arg\min_{\alpha} \mathcal{L}(\mathbf{s_X}^{\alpha})$$

$\mathbf{s_X}$ is the per-channel average activation magnitude; $\alpha\in[0,1]$ by grid search ($\alpha=0$ is no scaling, i.e. RTN). Weight clipping is then applied "to minimize the MSE error of quantization" (p.5); no equation is given for the clipping search.

## Algorithm (pseudocode)

The paper has no algorithm box. Reconstructed from Sec. 3.2 and Sec. 5.1:

```
input: FP16 model, calibration set (small, from the Pile), bits N, group size g (128), grid n=20
for each linear layer (or group of layers sharing an input) in order:
    X      <- cached input features from calibration data
    s_X    <- mean(|X|) per input channel
    best   <- (inf, None)
    for alpha in {0, 1/n, ..., (n-1)/n}:            # grid over [0,1], grid size 20 (Sec 5.1)
        s    <- s_X ** alpha
        loss <- || Q(W diag(s)) (diag(s)^-1 X) - W X ||
        if loss < best.loss: best <- (loss, s)
    W <- W diag(best.s); fold diag(best.s)^-1 into the preceding operator
    search a clipping threshold for W that minimizes output MSE   # stated, not specified
    W <- Q(W)                                        # group-wise RTN, group size g
```

[FROM MEMORY] In the released llm-awq code the loss is evaluated at the output of the module that consumes the scaled input (several linears sharing one input are searched jointly), the scale is normalized as `s / sqrt(max(s)*min(s))`, and calibration proceeds block by block with the already-scaled earlier blocks. None of this is stated in the PDF.

## Empirical numbers

All perplexities are WikiText-2 unless noted.

**Table 1 (p.4), INT3-g128, keep a fraction of channels in FP16:**

| Model | FP16 | RTN | act 0.1% | act 1% | act 3% | W 0.1% | W 1% | W 3% | rand 0.1% | rand 1% | rand 3% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| OPT-1.3B | 14.62 | 119.00 | 25.03 | 16.91 | 16.68 | 108.71 | 98.55 | 98.08 | 119.76 | 109.38 | 61.49 |
| OPT-6.7B | 10.86 | 23.54 | 11.58 | 11.39 | 11.36 | 23.41 | 22.37 | 22.45 | 23.54 | 24.23 | 24.22 |
| OPT-13B | 10.13 | 46.04 | 10.51 | 10.43 | 10.42 | 46.07 | 48.96 | 54.49 | 44.87 | 42.00 | 39.71 |

Selecting by weight norm is no better than random; selecting by activation magnitude recovers most of the loss at 0.1%.

**Table 2 (p.4), OPT-6.7B, multiply the 1% salient channels by s:**

| | s=1 | s=1.25 | s=1.5 | s=2 | s=4 |
|---|---|---|---|---|---|
| proportion of $\Delta'\neq\Delta$ | 0% | 2.8% | 4.4% | 8.2% | 21.2% |
| average $\Delta'/\Delta$ | 1 | 1.005 | 1.013 | 1.038 | 1.213 |
| average $\frac{\Delta'}{\Delta}\cdot\frac1s$ | 1 | 0.804 | 0.676 | 0.519 | 0.303 |
| Wiki-2 PPL | 23.54 | 12.87 | 12.48 | 11.92 | 12.36 |

Best at s=2; s=4 is worse because 21.2% of groups get a larger step.

**Table 3 (p.4), OPT, INT3-g128 ablation:**

| | 1.3B | 2.7B | 6.7B | 13B | 30B |
|---|---|---|---|---|---|
| FP16 | 14.62 | 12.47 | 10.86 | 10.13 | 9.56 |
| RTN | 119.47 | 298.00 | 23.54 | 46.04 | 18.80 |
| 1% FP16 | 16.91 | 13.69 | 11.39 | 10.43 | 9.85 |
| s = 2 | 18.63 | 14.94 | 11.92 | 10.80 | 10.32 |
| AWQ | 16.32 | 13.58 | 11.39 | 10.56 | 9.77 |

AWQ beats fixed s=2 everywhere and matches or beats 1% FP16 except at 13B (10.56 vs 10.43).

**Table 4 (p.7), Llama-2 and LLaMA:**

| | | L2-7B | L2-13B | L2-70B | 7B | 13B | 30B | 65B |
|---|---|---|---|---|---|---|---|---|
| FP16 | - | 5.47 | 4.88 | 3.32 | 5.68 | 5.09 | 4.10 | 3.53 |
| INT3-g128 | RTN | 6.66 | 5.52 | 3.98 | 7.01 | 5.88 | 4.88 | 4.24 |
| | GPTQ | 6.43 | 5.48 | 3.88 | 8.81 | 5.66 | 4.88 | 4.17 |
| | GPTQ-R | 6.42 | 5.41 | 3.86 | 6.53 | 5.64 | 4.74 | 4.21 |
| | AWQ | 6.24 | 5.32 | 3.74 | 6.35 | 5.52 | 4.61 | 3.95 |
| INT4-g128 | RTN | 5.73 | 4.98 | 3.46 | 5.96 | 5.25 | 4.23 | 3.67 |
| | GPTQ | 5.69 | 4.98 | 3.42 | 6.22 | 5.23 | 4.24 | 3.66 |
| | GPTQ-R | 5.63 | 4.99 | 3.43 | 5.83 | 5.20 | 4.22 | 3.66 |
| | AWQ | 5.60 | 4.97 | 3.41 | 5.78 | 5.19 | 4.21 | 3.62 |

**Table 5 (p.7), AWQ only, no baselines:** Mixtral-8x7B 5.94 / 6.05 / 6.52 and Mistral-7B 4.14 / 4.30 / 4.83 for FP16 / INT4-g128 / INT3-g128.

**Table 6 (p.8), OpenFlamingo-9B, COCO CIDEr, 0/4/8/16/32-shot, Δ(32-shot):**
- FP16: 63.73 / 72.18 / 76.95 / 79.74 / 81.70
- INT4-g128 RTN: 60.24 / 68.07 / 72.46 / 74.09 / 77.13, -4.57
- INT4-g128 GPTQ: 59.72 / 67.68 / 72.53 / 74.98 / 74.98, -6.72
- INT4-g128 AWQ: 62.57 / 71.02 / 74.75 / 78.23 / 80.53, -1.17
- INT3-g128 RTN: 46.07 / 55.13 / 60.46 / 63.21 / 64.79, -16.91
- INT3-g128 GPTQ: 29.84 / 50.77 / 56.55 / 60.54 / 64.77, -16.93
- INT3-g128 AWQ: 56.33 / 64.73 / 68.79 / 72.86 / 74.47, -7.23

GPTQ is worse than RTN here at INT4 32-shot and at INT3 0-shot. The GPTQ INT4 16-shot and 32-shot entries are both printed as 74.98; the Δ of -6.72 is consistent with 74.98, so it may be genuine, but it looks like a possible copy error.

**Table 7 (p.8), VILA, INT4-g128:** e.g. VILA-7B vs VILA-7B-AWQ: VQAv2 80.3/80.1, GQA 63.1/63.0, VizWiz 59.6/57.8, MME 1489.4/1486.3. VILA-13B vs AWQ: VQAv2 80.5/80.4, VizWiz 63.1/63.0, MME 1553.6/1552.9. The caption says "lossless"; VizWiz on 7B drops 1.8.

**Table 8 (p.8), INT4-g128:**
- MBPP, CodeLlama-7b-Instruct-hf, pass@1 / pass@10: FP16 38.53/49.77, RTN 37.51/48.49, GPTQ 31.97/44.75, AWQ 40.64/49.25.
- GSM8K, Llama-2 7B/13B/70B: FP16 13.87/26.16/56.41, RTN 11.07/21.23/53.98, GPTQ 12.13/24.26/56.03, AWQ 13.57/25.25/56.40.

**Table 9 (p.9), OPT, INT2-g64:**

| | 1.3B | 2.7B | 6.7B | 13B | 30B |
|---|---|---|---|---|---|
| FP16 | 14.62 | 12.47 | 10.86 | 10.13 | 9.56 |
| RTN | 10476 | 193210 | 7622 | 17564 | 8170 |
| GPTQ | 46.67 | 28.15 | 16.65 | 16.74 | 11.75 |
| AWQ + GPTQ | 35.71 | 25.70 | 15.71 | 13.25 | 11.38 |

**Figure 5 (p.7), Vicuna INT3-g128, GPT-4 judged, 80 questions × 2 orderings = 160 trials (p.8):** AWQ has more wins than RTN and GPTQ at 7B and 13B. Bar values are in the extraction (52/75/71, 5/1/3, 23/4/6 and 47/57/57, 11/6/9, 22/17/14) but I cannot map them to method and outcome with confidence.

**Figure 2 (p.3):** OPT-6.7B INT3-g128, RTN PPL 43.2, 1% FP16 PPL 13.0, scaling PPL 13.0.

## Calibration setup and sensitivity

- Dataset: "a small calibration set from the Pile" (Sec. 5.1, p.7), chosen to avoid overfitting a downstream domain. The main-table sample count and sequence length are **not stated** anywhere in the PDF. [FROM MEMORY] The released code defaults to 128 samples of 512 tokens.
- Grid size 20 for α (Sec. 5.1, p.7).
- Evaluation: WikiText-2 perplexity.
- **Calibration size, Figure 8(a), p.10**: OPT-6.7B INT3-g128, x-axis 8/16/32/64/128/192/256 calibration sequences × 2048 tokens, y-axis PPL roughly 13 to 14. Claim: AWQ with 16 sequences beats GPTQ with 192, "10× smaller" (16 vs 192 is 12×). Individual points are not recoverable from the extraction.
- **Calibration distribution, Figure 8(b), p.10**: OPT-6.7B INT3-g128, two Pile subsets, 1k held-out eval samples, no overlap.

| Calib \ Eval | GPTQ PubMed | GPTQ Enron | AWQ PubMed | AWQ Enron |
|---|---|---|---|---|
| PubMed | 32.48 | 50.41 | 32.56 | 45.07 |
| Enron | 34.81 | 45.52 | 33.16 | 44.57 |

Mismatch penalty: GPTQ +2.33 (PubMed eval) and +4.89 (Enron eval); AWQ +0.60 and +0.50. In-domain GPTQ is marginally better on PubMed (32.48 vs 32.56) and worse on Enron (45.52 vs 44.57).

Limits of this evidence: one model, one bit-width, two domains, no seeds or variance, and the paper does not say which GPTQ variant (reordered or not) was used in Figure 8.

## 2 vs 3 vs 4 bits

- **4-bit (g128)**: gains over RTN are small on perplexity. Llama-2-7B 5.73 to 5.60, Llama-2-13B 4.98 to 4.97, LLaMA-30B 4.23 to 4.21 (Table 4). GPTQ, GPTQ-R and AWQ are within about 0.05 of each other except LLaMA-7B where plain GPTQ is 6.22. The differences show up more on task metrics: MBPP, GSM8K, COCO CIDEr (Tables 6, 8).
- **3-bit (g128)**: the main regime. AWQ leads by 0.1 to 0.3 PPL over GPTQ-R on LLaMA/Llama-2 (Table 4). On OPT, RTN is erratic and non-monotone in model size (119.47, 298.00, 23.54, 46.04, 18.80; Table 3), while AWQ stays within 0.2 to 1.7 PPL of FP16.
- **2-bit (g64)**: note the group size changes from 128 to 64. RTN collapses (PPL in the thousands to 193210). AWQ alone is **not reported** at 2 bits; only GPTQ and AWQ+GPTQ are (Table 9). Even combined, 2-bit stays far from FP16 (e.g. 35.71 vs 14.62 on OPT-1.3B). No 2-bit LLaMA results.
- No results without grouping (per-channel or per-tensor) at any bit-width.

## Cross-layer / cross-block error

The paper says essentially nothing. The objective (Eq. 4) is local to one layer's output against its own FP output. There is no analysis of how error accumulates across layers or blocks, no block-level or end-to-end objective, and no statement of whether calibration inputs to later layers come from the quantized or the FP prefix. The only cross-layer element is that $\mathrm{diag}(\mathbf{s})^{-1}$ is folded into the previous operator (p.5), an exact equivalent transformation. The orthogonality claim with GPTQ (Table 9) is the only interaction evidence: scaling first, then GPTQ's within-layer compensation.

## Compute cost

- **Quantization-time cost is not reported**: no GPU-hours, wall-clock or memory for the search. The only statement is that the grid search is "fast" (p.5).
- Inference (TinyChat, Sec. 4 and 5.4): Llama-2-7B on RTX 4090, 20 generated tokens take 310 ms vs 10 ms for a 200-token context (Fig. 3a, p.5-6). 4090 peak 165 TFLOPS, 1 TB/s bandwidth; FP16 generation has arithmetic intensity about 1, W4A16 about 4 (p.6). Speedup 2.7-3.9× over Huggingface FP16 on 4090 (p.11); up to 3.9× on 4090 and 3.5× on Orin (Fig. 9 caption, p.10); 3.2-3.3× average (p.2, p.11). Llama-2-7B: 52 to 62 tokens/s from FP16 kernel fusion alone, then a further 3.1× from quantized kernels (p.11). Llama-2-13B at 33 tokens/s on an 8GB laptop 4070 (p.11; the introduction says 30 tokens/s, p.2). Up to 1.7× over llama.cpp on Orin; 1.2-3.0× over existing systems; at least 2.6× over AutoGPTQ (Fig. 10, p.11). 0.7 tokens/s for 7B models on Raspberry Pi 4B (p.11). Benchmark protocol: batch 1, 4-token prompt, 200 generated tokens, median latency (p.11).
- Table 10 (p.10), tokens/s on A100 / 4090 / Orin: VILA-7B FP16 81.6 / 58.5 / 11.5, AWQ 155.3 / 168.1 / 35.6; VILA-13B FP16 48.5 / OOM / 6.1, AWQ 102.1 / 99.0 / 17.5.
- SIMD-aware packing: up to 1.2× on ARM NEON (p.6, Fig. 4).

## Hidden assumptions and implementation tricks

- The derivation treats one scalar weight; the method scales whole input channels. Assumption 2 ($\Delta'\approx\Delta$) is exactly what fails when a full channel is scaled, and Table 2 shows it failing at 8.2% of groups for s=2.
- RoundErr is assumed independent of $s$ and of $w/\Delta$. At 2-3 bits with few levels this is a rough approximation.
- $\Delta = \max|\mathbf{w}|/2^{N-1}$ is a symmetric absmax quantizer in the analysis; the experiments' quantizer (symmetric or asymmetric, zero-point) is not specified.
- The search space is one scalar α per layer, not a per-channel optimum. Saliency is defined only through mean $|x|$, with no weight term in the printed Eq. 5.
- Weight clipping is part of the reported AWQ numbers but there is no ablation separating scaling from clipping. Table 3 isolates fixed s=2 vs searched AWQ, not clip vs no-clip.
- Group size 128 everywhere except INT2 (g64). RTN "is actually quite strong" at g128 (p.7), which shrinks all gaps at 4 bits.
- The norm in Eq. 4 is unspecified.
- GPTQ is said to need a "reordering trick" for LLaMA-7B and OPT-66B (p.2); plain GPTQ gets 8.81 on LLaMA-7B INT3 against RTN 7.01 (Table 4).
- For VLMs only the language part is quantized (p.9).
- TinyChat: on-the-fly dequantization fused into MM/MV kernels; interleaved packing w0,w16,w1,w17,... for 128-bit NEON; on GPU pack 8 weights as w{0,2,4,6,1,3,5,7}; fused layernorm, fused QKV, preallocated KV cache (p.6).

## Appendix findings

None: this version has no appendix.

## Contradictions and inconsistencies

Stated against other work:
- GPTQ overfits the calibration set and distorts out-of-distribution features (p.2, Fig. 8). Supported by Figure 8(b), and by GPTQ underperforming RTN on MBPP (31.97 vs 37.51, Table 8) and on OpenFlamingo (Table 6).
- AdaRound, BRECQ and ZeroQuant are excluded on the grounds that they need backpropagation and "do not outperform GPTQ" (p.7); no numbers given.
- STE-style learned scaling is said to converge unstably (p.5); no evidence shown.
- BLOOM is excluded as "generally worse in quality" (p.7).

Internal to the PDF:
- Figure 2 gives OPT-6.7B INT3-g128 RTN PPL 43.2 and 13.0 for both 1% FP16 and scaling (p.3); Tables 1-3 give 23.54, 11.39 and 11.39-11.92 for the same nominal setting (p.4).
- Sec. 3.2 (p.5) cites "Table 5" for the OPT ablation; that content is Table 3. Table 5 is Mistral/Mixtral.
- OPT-1.3B RTN is 119.00 in Table 1 and 119.47 in Table 3.
- "10× smaller calibration set" is 16 vs 192 sequences.
- Table 7's caption claims lossless on all benchmarks while VizWiz on VILA-7B drops from 59.6 to 57.8.
- Table 5's caption claims "superior" performance with no baseline in the table.
- Llama-2-13B on the 4070 is 30 tokens/s on p.2 and 33 tokens/s on p.11.

## Limitations and open questions

- No limitations section. No variance, seeds or confidence intervals anywhere.
- Calibration sample count and sequence length for the main tables are missing, so Table 4 is not reproducible from the PDF alone.
- AWQ alone at 2 bits is never shown; Table 9 only shows it helps GPTQ.
- No ablation of clipping, of grid size, of group size, or of α values chosen per layer.
- No measurement of error accumulation across layers; open whether a layer-local objective is what limits 2-bit performance.
- Calibration robustness is shown on one model at one bit-width; whether the GPTQ gap persists at 4 bits or on LLaMA is untested here.
- Quantization-time cost is not reported, so the "fast" claim against GPTQ is unquantified.
- Why selection by weight norm is no better than random (Table 1) is asserted as a hypothesis ("input features with larger magnitudes are generally more important", p.3), not tested.
