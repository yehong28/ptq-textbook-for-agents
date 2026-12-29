# KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization

- **Authors (p.1):** Coleman Hooper, Sehoon Kim, Hiva Mohammadzadeh, Michael W. Mahoney, Yakun Sophia Shao, Kurt Keutzer, Amir Gholami
- **Affiliations (p.1):** UC Berkeley; ICSI; LBNL
- **Venue/date (p.1 footer):** NeurIPS 2024 (38th). arXiv:2401.18079v6 [cs.LG], 28 May 2025
- **Code (p.1):** https://github.com/SqueezeAILab/KVQuant
- **PDF:** `ptq/inbox/pdf/KVQuant.pdf` (27 pages). Title matches filename.
- **Scope warning:** this is *activation (KV cache) quantization*, not weight PTQ. Weights stay fp16 except in Table 5. Relevant to a weight-PTQ survey mainly for: Fisher-weighted non-uniform codebooks, dense-and-sparse outliers, calibration robustness, 2/3/4-bit behaviour, and one stated cross-layer error hypothesis.

## Read coverage

Read from the page-marked text `ptq/inbox/text/KVQuant.txt`, all 27 pages: main text pp.1-10, references pp.11-13, appendices A-S pp.14-27. PDF page count confirmed with pypdf (27). Nothing skipped.
Extraction caveats: figures are text-only (Fig. 2, 3, 4 axes only; Fig. 3 curves not recoverable, only the "3.7x / 4.8x / 6.8x" labels). Equations 1-7 and the Appendix D derivation are linearised but legible. Tables are one-cell-per-line; I re-assembled them by column order. Table 3 (LongBench) row cells are partly run together but all 17 values per row are countable. No table is unreadable.

## Core problem

For long contexts the KV cache, not the weights, dominates memory: size is $2\,n\,h\,d\,e\,b\,l$ (layers, heads, head dim, bytes/element, batch, seq len) (Sec. 2.1, p.3). LLaMA-7B at 128K: KV cache 64 GB vs 12.6 GB weights (Table 7, p.14; Fig. 1 left: 98% vs 2% at 128K, 16%/84% at 512). Prior KV quantization (per-token uniform with grouping: ATOM, FlexGen) degrades below 4 bits (Sec. 2.2, p.3).

## Method and mathematics

Five components (Fig. 1 right, p.2, LLaMA-7B Wikitext-2 PPL, 3-bit): int3 per-token 10.87 -> per-channel Keys 7.05 -> pre-RoPE Keys 6.23 -> non-uniform (nuq3) 5.94 -> 1% outliers 5.75; fp16 5.68.

**1. Per-channel Key quantization (Sec. 3.1, p.4).** Keys have fixed outlier *channels* (Fig. 2, p.4), so share scale/zero-point along the channel dimension. Values stay per-token.

**2. Pre-RoPE Key quantization (Sec. 3.2, pp.4-5; App. C, pp.15-16).** $\tilde K_n = R^d_{\theta,n} K_n$ rotates channel pairs by position-dependent angles $n\theta_i$, $\theta_i = 10000^{-2(i-1)/d}$, smearing outlier-channel magnitude across the pair. Cache $K_n$ quantized, apply RoPE after dequantization using the element-wise form (Eq. 3):
$$R^d_{\theta,n}x = x \odot \cos(n\theta) + \mathrm{rot}(x)\odot \sin(n\theta),\quad \mathrm{rot}(x) = (-x_{d/2+1..d},\, x_{1..d/2}).$$

**3. nuqX: per-layer sensitivity-weighted non-uniform datatype (Sec. 3.3, p.5; App. D p.16; App. E pp.16-17).**
Sensitivity derivation (App. D), with $J = \partial L/\partial A$, first-order Taylor, and zero-mean (stated as Gaussian) independent perturbations so cross terms vanish:
$$\mathbb{E}_{\Delta A}\big[|L(A)-L(A+\Delta A)|^2\big] \approx \mathbb{E}\big[(J^\top \Delta A)^2\big] = \sum_i J_i^2\,\mathbb{E}[\Delta A_i^2].$$
With $F_{ii}=J_i^2$ (diagonal Fisher), objective (Eq. 1):
$$Q^* \simeq \arg\min_Q \sum_{i=1}^N F_{ii}\,(A_i - Q(A_i))^2 .$$
Per-vector normalisation (Eq. 4-5): $A_{i,\mathrm{norm}} = (A_i - z_i)/s_i$, $Q(A_i) = s_i\,Q(A_{i,\mathrm{norm}}) + z_i$, hence $\Delta A_i = s_i\,\Delta A_{i,\mathrm{norm}}$ and (Eq. 6-7):
$$Q^* = \arg\min_Q \sum_i F_{ii}\, s_i^2\,(A_{i,\mathrm{norm}} - Q(A_{i,\mathrm{norm}}))^2 .$$
So it is 1-D weighted k-means with weights $F_{ii}s_i^2$ over all normalised elements of a layer's Keys (or Values), giving $2^X$ shared signposts per layer per K/V; each channel (K) or token (V) is normalised to $[-1,1]$ and rescaled.

**4. Per-vector dense-and-sparse (Sec. 3.4, pp.5-6).** Outlier thresholds per channel (Keys, calibrated offline) or per token (Values, online topk); outliers stored fp16 in CSC (Keys) / CSR (Values); the rest normalised to $[-1,1]$ and quantized with nuqX (k-means ignores outliers).

**5. Attention-sink-aware (Sec. 3.5, p.6).** Keep the first token in fp16, and exclude it from calibration of signposts and Key scales.

### Pseudocode (reconstructed from Sec. 3.3-3.7, App. L, M, R)

```
OFFLINE (16 samples x 2K tokens, Wikitext-2 train):
  run fp16 model, backprop loss -> A_l (pre-RoPE K, V) and J_l = dL/dA_l per layer; F = J^2
  drop token 0 (attention sink)
  for each layer l:
    Keys:   per channel c: thresholds (lo_c, hi_c) at outlier fraction p (e.g. 1%)
            s_c, z_c from remaining range (z_c kept fp16)
    Values: per token t (computed on calibration data only for datatype fitting)
    normalise non-outliers to [-1,1]
    signposts_l^{K}, signposts_l^{V} = weighted_kmeans_1d(A_norm, w = F * s^2, k = 2^X)

ONLINE (per generated token, per layer):
  K_new (pre-RoPE): outliers = |K| outside offline (lo_c,hi_c) -> append CSC column
                    idx = nearest signpost((K - z_c)/s_c) -> append X-bit codes
  V_new: topk on CPU -> per-token thresholds, s_t, z_t -> append CSR row; quantize rest
  token 0 kept fp16
  attention: dequant K via LUT * s_c + z_c, apply RoPE(n) element-wise, dot with Q~;
             dense LUT matvec + balanced sparse matvec fused in one kernel call
```
Prefill: K/V matmuls use fp16 Keys/Values, then compress (App. M, p.22).

## Calibration setup and sensitivity

- **Setup:** 16 samples, sequence length 2K, Wikitext-2 training set, plus the corresponding gradients (Sec. 4.1 p.7; App. M p.21). Used for per-channel Key scales/zero-points/outlier thresholds and the nuq signposts for K and V. Value scales/thresholds are online.
- **Calibration dataset swap (App. Q, Table 21, p.25; model not named in caption, numbers match LLaMA-7B):**

| Datatype | Wiki2 eval, calib Wiki2 | Wiki2 eval, calib C4 | C4 eval, calib Wiki2 | C4 eval, calib C4 |
|---|---|---|---|---|
| 4-bit, 1% | 5.69 | 5.70 | 7.09 | 7.09 |
| 3-bit, 1% | 5.75 | 5.75 | 7.13 | 7.13 |
| 2-bit, 1% | 6.05 | 6.07 | 7.38 | 7.38 |

  Max shift 0.02 PPL (2-bit). Only with 1% outliers; no dense-only swap is reported.
- **Offline vs online Key scales (Table 14, p.21, LLaMA-7B):** nuq3 5.91 online vs 5.94 offline; nuq3-1% 5.75 vs 5.75. Paper's reading (p.20): outlier removal makes offline calibration insensitive to calibration/eval range mismatch.
- **Not tested:** number of samples, sequence length, seeds, variance across calibration draws. No error bars anywhere.

## Results at 2 / 3 / 4 bits

Wikitext-2 PPL, Table 1 (p.7) / Table 18 (p.23). fp16: LLaMA-7B 5.68, 13B 5.09, 30B 4.10, 65B 3.53; Llama-2-7B 5.12, 13B 4.57, 70B 3.12; Llama-3-8B 5.54, 70B 2.59; Mistral-7B 4.76.

| Method | L-7B | L-13B | L-30B | L-65B | L2-7B | L2-13B | L2-70B | L3-8B | L3-70B | Mistral | bits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| int4 | 5.98 | 5.32 | 4.34 | 3.73 | 5.66 | 5.01 | 3.31 | 7.89 | 14.03 | 4.97 | 4.00-4.02 |
| ATOM-4bit | 5.77 | 5.16 | 4.16 | 3.57 | 5.32 | 4.71 | 3.16 | 5.78 | 2.73 | 4.82 | 4.16 |
| FlexGen-4bit | 5.73 | 5.14 | 4.14 | 3.56 | 5.25 | 4.66 | 3.14 | 5.68 | 2.66 | 4.80 | 4.31 |
| KVQuant-4bit | 5.72 | 5.13 | 4.13 | 3.55 | 5.16 | 4.60 | 3.13 | 5.60 | 2.62 | 4.80 | 4.00-4.02 |
| KVQuant-4bit-1% | 5.69 | 5.10 | 4.11 | 3.54 | 5.13 | 4.58 | 3.13 | 5.56 | 2.60 | 4.78 | 4.32-4.35 |
| int3 | 10.87 | 8.69 | 6.82 | 6.37 | 22.71 | 18.26 | 7.68 | 125 | 158 | 7.64 | 3.00-3.02 |
| nf3 | 7.33 | 6.21 | 5.46 | 4.44 | 9.96 | 9.50 | 4.06 | 61.07 | 98.64 | 6.30 | 3.00-3.03 |
| ATOM-3bit | 6.17 | 5.47 | 4.44 | 3.78 | 6.15 | 5.34 | 3.33 | 7.50 | 4.11 | 5.16 | 3.15 |
| FlexGen-3bit | 5.93 | 5.29 | 4.26 | 3.66 | 5.64 | 4.98 | 3.23 | 6.38 | 3.23 | 5.00 | 3.30 |
| KVQuant-3bit | 5.87 | 5.25 | 4.25 | 3.63 | 5.34 | 4.71 | 3.18 | 5.84 | 2.72 | 4.98 | 3.00-3.02 |
| KVQuant-3bit-1% | 5.75 | 5.14 | 4.15 | 3.57 | 5.17 | 4.61 | 3.15 | 5.64 | 2.63 | 4.82 | 3.32-3.35 |
| int2 | 11779 | 69965 | 1470 | 7272 | 4708 | 3943 | 976 | 2841 | 2164 | 573 | 2.00-2.02 |
| ATOM-2bit | 37.37 | 41.77 | 16.49 | 13.63 | 118 | 93.09 | 18.31 | 200 | 2092 | 51.96 | 2.14 |
| FlexGen-2bit | 11.09 | 9.84 | 6.60 | 5.54 | 25.69 | 26.83 | 5.93 | 57.82 | 43.69 | 12.47 | 2.28 |
| KVQuant-2bit | 7.23 | 5.82 | 4.87 | 4.03 | 7.03 | 9.59 | 3.45 | 7.04 | 3.49 | 6.84 | 2.00-2.02 |
| KVQuant-2bit-1% | 6.01 | 5.36 | 4.35 | 3.70 | 5.41 | 4.78 | 3.26 | 6.04 | 2.82 | 5.14 | 2.32-2.35 |

(nf4, nf2 rows omitted here; see Table 18.) C4 (Table 19, p.24): fp16 LLaMA-7B 7.08; KVQuant-4bit-1% 7.09, 3bit-1% 7.13, 2bit-1% 7.33; KVQuant-2bit dense 8.52; FlexGen-2bit 13.91; Llama-2-13B KVQuant-2bit 15.36 vs fp16 6.05.

Pattern by bit-width:
- **4-bit:** everything with grouping is near-lossless; KVQuant's gain over FlexGen is <= 0.09 PPL (Llama-2-7B) while using fewer bits. Outliers add ~0.01-0.04.
- **3-bit:** ungrouped uniform collapses on newer models (int3 Llama-3-8B 125, Llama-3-70B 158). KVQuant-3bit-1% within 0.10 of fp16 on all ten models (largest: Llama-3-8B 5.64 vs 5.54).
- **2-bit:** dense-only nuq2 is unstable and non-monotonic in model size. Without sink-awareness (Table 17, p.23): LLaMA-7B 8.47, 13B 7.29, 30B 6.08, 65B 9.19; Llama-2-7B 11.20, 13B 23.34; Llama-3-8B 16.63. 0.1% outliers already fixes most of it (65B 9.19 -> 4.00; Llama-2-13B 23.34 -> 5.33). With 1% + sink: gap to fp16 0.17-0.50.
- Component value grows as bits shrink: sink-awareness (Table 13, p.20) nuq4 LLaMA-7B 5.72 -> 5.72, nuq3 5.94 -> 5.87, nuq2 8.47 -> 7.23; Llama-2-13B nuq2 23.34 -> 9.59; Llama-3-8B nuq2 16.63 -> 7.04. With 1% outliers the sink gain shrinks (nuq2-1% LLaMA-7B 6.05 -> 6.01; Llama-3-8B 6.29 -> 6.04).
- Memory (Sec. 4.1 p.7): 3.7x / 4.8x / 6.9x for 4/3/2-bit with 1% (Fig. 3 labels say 6.8x). 1% outliers cost ~0.32-0.35 bits.

### Ablations (LLaMA-7B, Wikitext-2, 3-bit unless noted)
- Table 9 (p.18): int3 K-PT/V-PT 10.87; K-PC/V-PC **223**; K-PC/V-PT 7.05.
- Table 10 (p.18): post-RoPE 7.05, pre-RoPE 6.23 (per-channel Keys).
- Table 20 (p.25): with *per-token* Keys pre-RoPE is worse: int3 14.68 pre vs 10.87 post; int4 6.02 vs 5.98; int3-gs128 6.28 vs 6.17; int4-gs128 5.76 vs 5.77.
- Table 11 (p.19): int3 6.23; nf3 6.05; nuq3 unweighted k-means **6.84**; Fisher-weighted without $s_i^2$ 6.01; full nuq3 5.94. Llama-2-7B: 5.95 / 5.55 / 8.52 / 5.49 / 5.39. LLaMA-65B: int3 5.18, nf3 3.84, nuq3 3.68.
- Table 12 (p.19): nuq3 5.94; 0.1% per-matrix 5.89, per-vector 5.82; 1% per-matrix 5.85, per-vector 5.75. Cache at 128K: 12.0 / 12.2 / 13.3 GB.

### Long-context and downstream
- Passkey (Table 2, p.8, 50 samples): LLaMA-2-7B-32K nuq4-1%/nuq3-1%/nuq2-1% all >= 0.98 at 2K-32K; KIVI-2-gs32-r128 0.76/0.72/0.72/0.68/0.7 at 3.05 bits. Llama-2-70B-32K nuq2-1% drops to **0.74 at 32K** (0.98/0.98/0.96/1 at 2K-16K).
- LongBench (Table 3, p.9, LLaMA-2-7B-32K): avg fp16 31.96; KIVI 30.04 (3.17 bits); KVQuant-3bit-1% 31.21 (3.33 bits). MNews 22.15 -> 16.54 and PsgRetr 23 -> 19.5 are the visible losses.
- RULER (Table 4, p.9): avg fp16 56.40; KIVI 39.78 (3.05 bits); KVQuant-3bit-1% 53.65; KVQuant-2bit-1% 36.54 (2.33 bits). 2-bit collapses on Niah3 (98.6 -> 49.8), MKey2 (68.2 -> 23.4), MValue (55.95 -> 16.65), MQuery (64.5 -> 22.95). PPL hides this: the same config is only +0.3 to +0.5 PPL.
- Joint with SqueezeLLM weights (Table 5, p.10): w4-s45 5.77 -> 5.79 with nuq4-1% (LLaMA-7B), 5.17 -> 5.18 (13B); w3-s45 6.13 -> 6.23, 5.45 -> 5.52 with nuq3-1%. Errors roughly add; no joint calibration.

## Cross-layer / error propagation

No formal treatment; objective is per-layer, Fisher diagonal. Relevant statements:
- App. G (p.18): per-channel *Value* quantization gives PPL 223. Hypothesis: error from one Value channel is "localized to a single value in the output vector", so it accumulates in specific residual coordinates and grows "at later model layers". KIVI's alternative explanation is also cited: per-token confines error to individual tokens, so unimportant tokens do not corrupt the few heavily attended ones. Neither is tested.
- Sec. 3.5 (p.6): first-token (attention sink) error is disproportionately damaging; a token-wise analogue of a high-sensitivity direction.
- Fisher weights come from the end-to-end loss gradient, so downstream sensitivity is included to first order, but with no cross-element or cross-layer terms (diagonal, independence assumption in App. D).
- All layers get the same bit-width; no per-layer allocation, no sequential/propagated calibration (calibration is from fp16 activations, layers independent, App. L p.21).

## Compute cost

- Table 16 (p.21), LLaMA-65B, 16 samples: Fisher 2.8 min on 8x A100-80GB; per-layer calibration incl. k-means on Xeon Gold 6442Y: 4.5 min (4-bit), 2.7 (3-bit), 1.9 (2-bit). Sequential worst case <= 6 h at 4-bit (p.21).
- Table 15 (p.21): topk for 1% on length-4096 vector: 0.026 ms CPU, 0.088 ms GPU vs 0.172 ms QKV projection; fused 0.173 ms (Value projection computed first so CPU topk overlaps K/Q projections).
- Table 6 / 22 (pp.10, 26), A6000, LLaMA-2-7B-32K, microseconds at l=2K/4K/16K: Key fp16 33.3/59.1/219.4 vs nuq4-1% 25.6/39.9/126.3 (packing 4.5; dense 13.0/24.1/87.6; sparse 8.1/11.2/34.2). Value fp16 26.0/50.2/203.7 vs 22.1/37.9/124.5 (packing 4.1; dense 10.0/17.8/62.0; sparse 7.9/15.9/58.2). Kernels are 4-bit only.
- Memory (Table 8, p.15): LLaMA-7B 128K: fp16 64.0 GB, nuq4 16.0, nuq4-1% 17.3, nuq3 12.0, nuq3-1% 13.3, nuq2 8.0, nuq2-1% 9.3. 1M with nuq2: 64.1 GB; 10M: 611.5 GB.

## Hidden assumptions and implementation tricks

- fp16 zero-point for per-channel Keys, because some channels are all-positive or all-negative and an integer zero-point falls out of range (App. G, p.18).
- Bit accounting (App. M, p.22): assumes 128K sequence so per-channel metadata amortises to ~0; NF/NUQ zero-point and scale 16-bit each; sparse: 32-bit per-token pointers, 16-bit values and indices. At short contexts the true average bits are higher.
- Baselines use post-RoPE per-token Keys (stronger, Table 20), and ATOM/FlexGen at 3/2-bit are the authors' extensions, not the original papers' configs (Table 1 caption).
- One per-layer LUT rescaled per vector is what makes the kernel cheap (App. R, p.26): a per-channel codebook would need a different LUT per element along the reduction axis.
- CSC for Keys, CSR for Values so that appending a token is an append (App. R, pp.25-26); balanced SpMV with 10 nonzeros per thread.
- Perplexity is teacher-forced over the full max context (2K LLaMA, 4K Llama-2, 8K Llama-3/Mistral) (App. M, p.22), so Table 11's caption "2K/4K/8K" matters when comparing to weight-PTQ papers that use 2048 everywhere.
- Evaluating on Wikitext-2 test after calibrating on Wikitext-2 train is in-domain; Table 21 is the only out-of-domain check.

## Buried in appendices

- Unweighted k-means is *worse than uniform* (Table 11: 6.84 vs 6.23; Llama-2-7B 8.52 vs 5.95). Sensitivity weighting is necessary, not a refinement.
- Pre-RoPE helps only with per-channel Keys; it hurts per-token (Table 20).
- nuq2 dense-only is erratic across model sizes (Table 17) and 0.1% outliers is the cheapest large fix.
- Llama-3 is far more fragile to naive KV quantization than LLaMA-1 (int4 Llama-3-70B 14.03 vs fp16 2.59; nf3 98.64) (Table 17/18).

## Inconsistencies inside the paper

- Sec. 4.1 (p.7) says Atom and FlexGen use group sizes "64 and 128, respectively"; Table 1/18/19 captions say ATOM 128, FlexGen 64. Tables 17 vs 18 confirm ATOM = int-gs128, FlexGen = int-gs64.
- App. M (p.21-22) points to "Appendix L" for calibration-data robustness; it is in Appendix Q.
- Table 21 2-bit-1% Wiki2-calibrated values (6.05 / C4 7.38) match the *non*-sink-aware number (Table 13: 6.05) rather than the headline 6.01 / 7.33 (Tables 18, 19), so the robustness table appears to be run without attention-sink handling; not stated.
- nf2 LLaMA-13B: 5785 (Table 17) vs 5786 (Tables 1, 18).
- "less than 0.02" for 4-bit and "under 0.5" for 2-bit "across all models" (Sec. 4.1): Llama-3-8B is exactly +0.02 and +0.50, Mistral +0.02 (Table 18); the sentence sits next to Table 1, where it holds strictly for the four LLaMA models.
- 2-bit compression: 6.9x (Sec. 4.1) vs 6.8x (Fig. 3); "8x" (Sec. 4.4) refers to nuq2 without outliers.
- RULER "14% better" (p.9) is 13.87 absolute points (53.65 vs 39.78).

## Contradictions / disagreements with other work, as stated

- Against per-token KV quantization in FlexGen/ATOM: per-channel is better for Keys (Sec. 3.1).
- FlexGen reported 3-bit with grouping unacceptable (Sec. 2.2); KVQuant claims <0.1 PPL at 3-bit.
- KIVI (concurrent): agrees on per-channel Keys / per-token Values but needs fine grouping and an fp16 residual window; KVQuant claims offline calibration removes both. Different explanation for why per-channel Values fail (App. G). KVQuant argues KIVI's fp16 tail window helps recent context only, explaining its weaker retrieval (Sec. 4.2, p.8).
- SqueezeLLM's per-channel sensitivity k-means cannot be applied online to activations; replaced by per-layer offline codebook (Sec. 3.3).
- NormalFloat's Gaussian assumption is beaten by a data-derived codebook (App. I).

## Limitations and open questions

Stated (App. S, p.27): does not address training >100K-context models; latency measured only for generation, not prefill (batch compression of many K/V); sparse-matrix append copies previous data (blocked allocation planned).

Mine:
- Kernels and latency only at 4-bit; 2/3-bit results are simulated accuracy.
- No calibration sample-count or seed sensitivity; 16 x 2K fixed.
- Fisher diagonal with independence; no test of whether off-diagonal or cross-layer terms matter at 2-bit, where dense-only results are erratic.
- 2-bit PPL looks fine but RULER and 70B passkey at 32K show real failure; PPL is a weak proxy for KV-cache error.
- Per-layer uniform bit-width; no mixed precision across layers or between K and V.
- Offline Key thresholds assume calibration channel statistics transfer to 32K-context and other domains; only Wiki2 <-> C4 tested.
- Only RoPE models; GQA handled for Llama-2-70B but KIVI comparison there is missing (Table 2 caption).
