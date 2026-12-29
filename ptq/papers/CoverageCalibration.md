# Coverage-Based Calibration for Post-Training Quantization via Weighted Set Cover over Outlier Channels

- **PDF**: `ptq/inbox/pdf/CoverageCalibration.pdf`. The title on p.1 matches the paper named for this note (arXiv 2604.24008). The method is called CoverCal.
- **Authors (p.1)**: Ibne Farabi Shihab*†, Sanjeda Akter*, Anuj Sharma (* equal contribution; † corresponding author, ishihab@iastate.edu)
- **Affiliations (p.1)**: Department of Computer Science, Iowa State University (Shihab, Akter); Department of Civil, Construction & Environmental Engineering, Iowa State University (Sharma)
- **Venue or status (p.1 footer)**: the footer carries the NeurIPS 2025 template line (39th Conference on Neural Information Processing Systems). Nothing in the PDF says the paper was accepted, and the reference list cites 2026 items ([19] arXiv:2603.16105, [25] arXiv:2601.07197, [31] ICLR 2026; pp.10-11) that postdate that conference. My reading: a preprint typeset in the NeurIPS 2025 style; status otherwise unknown.
- **arXiv stamp (p.1 margin)**: arXiv:2604.24008v1 [cs.LG], 27 Apr 2026
- **Code**: none. No repository, URL or supplement pointer on any of the 15 pages.
- **Relevance to a PTQ chapter**: a calibration-sample-selection paper, not a quantizer. Quantization is off-the-shelf AWQ and GPTQ at INT4, group size 128 (pp.6-7). Its use here is as a claim about calibration sensitivity at 4 bits, to be weighed against `CalibrationOutliers.md`, `SelfCalibration.md`, `ZipCal.md` and `FragCal.md`, which it contradicts in effect size.

## Read coverage

- 15 pages, all read in full, in two forms: the page-marked text extraction (`ptq/inbox/text/CoverageCalibration.txt`) and the rendered three-page PDF chunks (`ptq/inbox/text/2604.24008/p001-003.pdf` to `p013-015.pdf`). Main text pp.1-9, references pp.9-11, appendices A-K pp.11-15.
- Equations (1)-(8), both algorithm boxes, all ten tables and the one figure were checked on the rendered pages. Every table cell in the text extraction agrees with the rendered tables.
- Figure 1 (p.12) is the only figure. Its values are printed in Table 5, so nothing is read off the plot. As rendered in the chunk PDF, the legend box appears to overlap the upper-left of the plot, so that the CoverCal marker at K = 64 (the headline point) and the left part of the FP16 line are not visible.
- References pp.9-11 were read. Fifteen of the 32 entries were checked against other PDFs or notes held in this project; eight of them do not match (Limitations, Mine, item 19).
- Not recoverable because not printed: per-cell standard deviations, per-seed values, the model behind Table 2, any data for the qualitative claims of App. E, any result for Algorithm 2, any result for Mistral-7B with GPTQ at K = 256.
- [FROM MEMORY] marks anything not in this PDF or another project file. The label Mine (or mine) marks my own derivation or recomputation from printed numbers.
- No text addressed to a reader or an agent was found in the PDF.

## Core problem

PTQ backends estimate per-layer statistics from about 128 calibration sequences, normally drawn uniformly at random from C4 or WikiText (p.1). The paper's diagnosis: a small set of hidden dimensions (outlier channels) carry activations far above the median. If no calibration sample activates such a channel, the quantizer sets that channel's scale from the non-outlier range, and inputs that activate it at inference are clipped. The error concentrates on the missed channels and can dominate the layer loss (p.2; App. K, p.15). A calibration set can therefore match the data distribution and still be poor for quantization (p.2).

Claimed fix: pick the K samples that jointly activate as much weighted outlier-channel mass as possible. That is a weighted maximum-coverage problem; the objective is monotone submodular, so greedy selection carries the (1 - 1/e) guarantee (pp.2, 4, 6). Selection runs on activation statistics from one FP16 pass over a 10,000-sequence pool and uses no GPU afterwards (pp.5-6). Headline effect at INT4, K = 128 under AWQ: +1.2 to +1.5 MMLU over random calibration, and CoverCal at K = 64 at or above random at K = 256 on LLaMA-3-8B (Tables 1 and 5, pp.7, 12).

What the paper says it does not claim (pp.2, 5, 15): a guarantee on the Frobenius loss of Eq. 1 or on accuracy; that this is the only sensible formulation; that outlier coverage explains PTQ in every regime.

## Mathematics

### As printed

**Layer-wise objective (Eq. 1, p.3).** For an $L$-layer model, $\mathbf W^{(l)}\in\mathbb R^{d_{out}\times d_{in}}$ the weight matrix of layer $l$, $\mathbf X^{(l)}\in\mathbb R^{d_{in}\times N}$ the calibration activations from the preceding layers:

$$\hat{\mathbf W}^{(l)} = \arg\min_{\hat{\mathbf W}} \left\lVert \mathbf W^{(l)}\mathbf X^{(l)} - \hat{\mathbf W}\mathbf X^{(l)} \right\rVert_F^2$$

The paper's premise (p.3): the quantization scales that minimize Eq. 1 depend on the statistics of $\mathbf X^{(l)}$, hence on the calibration set $\mathcal S$.

**Outlier score (Eq. 2, p.4).** $X^{(l)}_{c,s}$ is the activation of channel $c$ of layer $l$ on sample $s$:

$$o_c^{(l)}(\mathcal S) = \max_{s\in\mathcal S}\ \bigl\lvert X^{(l)}_{c,s}\bigr\rvert$$

**Threshold and outlier channels (p.4).** $\tau^{(l)} = \mu^{(l)} + 6\sigma^{(l)}$, with $\mu^{(l)},\sigma^{(l)}$ computed from activations over a reference pool. Channel $(l,c)$ is an outlier channel if it exceeds $\tau^{(l)}$ for at least one input of the reference pool. Assumption used in all experiments: reference pool = candidate pool $\mathcal P$, so the whole pool covers every outlier channel by construction and any shortfall is due to the budget $K$, not the pool (p.4).

**Coverage (Definition 3.1, Eq. 3, p.4).** With $\mathcal C$ the set of outlier channels:

$$\mathrm{Cov}(\mathcal S) = \bigl\{(l,c)\in\mathcal C : o_c^{(l)}(\mathcal S) > \tau^{(l)}\bigr\}$$

**Channel weight (Eq. 4, p.4).** $o_c^{(l,\mathrm{ref})}$ is the channel's outlier magnitude on the reference pool:

$$w_{l,c} = \left(\frac{o_c^{(l,\mathrm{ref})}}{\tau^{(l)}}\right)^{2}\cdot \bigl\lVert \mathbf W^{(l)}_{:,c}\bigr\rVert_2$$

The ratio is squared; the column norm is not (checked on the rendered page; the same form recurs in Eq. 6 and in the proof of Prop. 3.3). Stated rationale (p.4): clipping error grows quadratically with activation magnitude, the column norm measures how much the layer amplifies an error in channel $c$, and the product is called a first-order approximation to the channel's contribution to Eq. 1. No derivation is given.

**Selection problem (Eq. 5, p.4).**

$$\mathcal S^{*} = \arg\max_{\mathcal S\subseteq\mathcal P,\ \lvert\mathcal S\rvert\le K}\ \sum_{(l,c)\in\mathrm{Cov}(\mathcal S)} w_{l,c}$$

**Proposition 3.2 (p.4).** $F(\mathcal S)=\sum_{(l,c)\in\mathrm{Cov}(\mathcal S)} w_{l,c}$ is monotone submodular. Printed proof: adding a sample cannot shrink the covered set, so $F$ cannot fall; for $\mathcal A\subseteq\mathcal B$ the gain from adding $s$ is the weight of channels $s$ covers that the current set does not, and $\mathrm{Cov}(\mathcal A)\subseteq\mathrm{Cov}(\mathcal B)$ makes the gain at $\mathcal A$ at least the gain at $\mathcal B$.

**Surrogate model (Sec. 3.2, p.5).** Each outlier channel has a nonnegative deficit $\delta_{l,c}(\mathcal S)$ with two modeling assumptions:

- (M1) if $(l,c)\in\mathrm{Cov}(\mathcal S)$ then $\delta_{l,c}(\mathcal S)=0$;
- (M2) if $(l,c)\notin\mathrm{Cov}(\mathcal S)$ then $\delta_{l,c}(\mathcal S)\le o_c^{(l,\mathrm{ref})}/\tau^{(l)}$.

Surrogate loss (Eq. 6, p.5):

$$\mathcal L_{\mathrm{sur}}(\mathcal S) = \sum_{(l,c)\in\mathcal C} \bigl\lVert \mathbf W^{(l)}_{:,c}\bigr\rVert_2\cdot \delta_{l,c}(\mathcal S)^{2}$$

**Proposition 3.3, surrogate consistency (Eq. 7, p.5).** Under (M1)-(M2):

$$\mathcal L_{\mathrm{sur}}(\mathcal S)\ \le \sum_{(l,c)\in\mathcal C\setminus\mathrm{Cov}(\mathcal S)} w_{l,c}\ =\ \sum_{(l,c)\in\mathcal C} w_{l,c} - F(\mathcal S)$$

Printed proof: covered terms vanish by (M1); each uncovered term is at most $\lVert\mathbf W^{(l)}_{:,c}\rVert_2\,(o_c^{(l,\mathrm{ref})}/\tau^{(l)})^2 = w_{l,c}$ by (M2); sum over $\mathcal C$.

**Coverage matrices (Eq. 8, p.5; weighted form p.6).** For pool $\mathcal P=\{s_1,\dots,s_N\}$:

$$\mathbf M\in\{0,1\}^{N\times\lvert\mathcal C\rvert},\qquad M_{i,(l,c)} = \mathbf 1\bigl[\lvert X^{(l)}_{c,s_i}\rvert > \tau^{(l)}\bigr],\qquad \widetilde M_{i,(l,c)} = M_{i,(l,c)}\, w_{l,c}$$

**Theorem 4.1 (p.6).** For an optimal $\mathcal S_K^{*}$ of Eq. 5 and the output of Algorithm 1:

$$F\bigl(\mathcal S_K^{\mathrm{greedy}}\bigr)\ \ge\ (1-1/e)\,F\bigl(\mathcal S_K^{*}\bigr)$$

No proof; cited to Nemhauser, Wolsey and Fisher (1978).

### Scope stated by the authors

- Prop. 3.3 does not show that $\mathcal L_{\mathrm{sur}}$ bounds the Frobenius loss, that (M1) holds in practice, or that a lower surrogate means better accuracy (p.5).
- (M1) is optimistic: inference can exceed the calibration maximum, and rounding error is nonzero even when the range is right. (M2) is a worst case and can overstate the deficit. The surrogate treats channels independently, while Eq. 1 couples them through the weight matrix (App. I, p.14).
- The bound is said to be informative only when $F(\mathcal S_K^{*})$ is large relative to the total weighted mass (p.6).

### Steps the paper skips (mine)

**Submodularity, complete argument.** Write $A_s=\{(l,c)\in\mathcal C:\lvert X^{(l)}_{c,s}\rvert>\tau^{(l)}\}$ for the channels one sample activates. Because Eq. 2 is a maximum over samples, a channel is covered by $\mathcal S$ exactly when some $s\in\mathcal S$ covers it, so

$$\mathrm{Cov}(\mathcal S)=\bigcup_{s\in\mathcal S}A_s,\qquad F(\mathcal S\cup\{s\})-F(\mathcal S)=\sum_{j\in A_s\setminus\mathrm{Cov}(\mathcal S)}w_j\ \ge 0 .$$

For $\mathcal A\subseteq\mathcal B$, $A_s\setminus\mathrm{Cov}(\mathcal B)\subseteq A_s\setminus\mathrm{Cov}(\mathcal A)$, and the weights are nonnegative, so the gain at $\mathcal A$ is at least the gain at $\mathcal B$. Two facts are used that the printed proof leaves implicit: $w_{l,c}\ge 0$, and $w_{l,c}$ is fixed by the reference pool (it uses $o^{(l,\mathrm{ref})}_c$, not $o^{(l)}_c(\mathcal S)$). Also $F(\emptyset)=0$, which the greedy bound needs.

**Greedy bound, classical argument.** With $\mathcal S_i$ the greedy set after $i$ picks and $\lvert\mathcal S^{*}\rvert\le K$: monotonicity, then submodularity, then the greedy choice give

$$F(\mathcal S^{*})\le F(\mathcal S_i\cup\mathcal S^{*})\le F(\mathcal S_i)+\sum_{s\in\mathcal S^{*}\setminus\mathcal S_i}\bigl[F(\mathcal S_i\cup\{s\})-F(\mathcal S_i)\bigr]\le F(\mathcal S_i)+K\bigl[F(\mathcal S_{i+1})-F(\mathcal S_i)\bigr],$$

$$F(\mathcal S^{*})-F(\mathcal S_{i+1})\le\Bigl(1-\tfrac1K\Bigr)\bigl[F(\mathcal S^{*})-F(\mathcal S_i)\bigr]\ \Rightarrow\ F(\mathcal S^{*})-F(\mathcal S_K)\le\Bigl(1-\tfrac1K\Bigr)^{K}F(\mathcal S^{*})\le e^{-1}F(\mathcal S^{*}).$$

**Combined bound.** The paper describes the combination of Theorem 4.1 and Prop. 3.3 in words only (p.6). Written out, with $W_{\mathrm{tot}}=\sum_{(l,c)\in\mathcal C}w_{l,c}$:

$$\mathcal L_{\mathrm{sur}}\bigl(\mathcal S_K^{\mathrm{greedy}}\bigr)\ \le\ W_{\mathrm{tot}}-F\bigl(\mathcal S_K^{\mathrm{greedy}}\bigr)\ \le\ W_{\mathrm{tot}}-(1-1/e)\,F(\mathcal S_K^{*}).$$

Even if some $K$-subset covered everything, the guaranteed bound is only $W_{\mathrm{tot}}/e\approx 0.37\,W_{\mathrm{tot}}$.

### What these statements imply for the paper's own numbers (mine)

1. **The bound is weak at the operating point.** Table 2 (p.8) gives CoverCal's weighted coverage at K = 128 as 24.8% and Random's as 14.7%. Reading that column as $F(\mathcal S)/W_{\mathrm{tot}}$, Prop. 3.3 gives $\mathcal L_{\mathrm{sur}}\le 0.752\,W_{\mathrm{tot}}$ for CoverCal against $0.853\,W_{\mathrm{tot}}$ for Random, an 11.8% lower upper bound.
2. **No 128-subset can cover much.** Theorem 4.1 rearranged is $F(\mathcal S_K^{*})\le F(\mathcal S_K^{\mathrm{greedy}})/(1-1/e)$, so the optimum at K = 128 is at most $0.248/0.632 = 39.2\%$ of the weighted mass. At least 60.8% of the weighted outlier mass is uncovered by every possible 128-sample set from this pool. The regime the paper calls informative (previous subsection, p.6) is not reached.
3. **Covered channels carry below-average weight.** In Table 2 the weighted coverage is lower than the channel coverage for every method. The ratio is 0.875 (Random), 0.869 (Max-PPL), 0.933 (Max-ActVar), 0.922 (CoverCal). The set chosen by the weighted greedy therefore covers channels whose mean weight is 8% below the average outlier channel, which does not fit the text's account that the high-weight channels are covered first (p.8).

### Does the weight follow from Eq. 1? (mine)

**Activation-side error, the case the surrogate describes.** If the quantized layer sees $\mathbf X-\mathbf E$ in place of $\mathbf X$, the output error is $\mathbf W\mathbf E$ and

$$\lVert\mathbf W\mathbf E\rVert_F^2=\sum_c\lVert\mathbf W_{:,c}\rVert_2^2\,\lVert\mathbf E_{c,:}\rVert_2^2+\sum_{c\ne c'}\langle\mathbf W_{:,c},\mathbf W_{:,c'}\rangle\,\langle\mathbf E_{c,:},\mathbf E_{c',:}\rangle .$$

If an uncovered channel is clipped at $\tau$, then $E_{c,t}=\operatorname{sign}(X_{c,t})\,(\lvert X_{c,t}\rvert-\tau)_+$ and $\lVert\mathbf E_{c,:}\rVert_2^2\le n_c\,\tau^2\,(o_c/\tau-1)^2$, where $n_c$ counts the tokens above $\tau$. The diagonal term is then at most $\lVert\mathbf W_{:,c}\rVert_2^2\,n_c\,(\tau^{(l)})^2\,(o_c/\tau^{(l)}-1)^2$. Against Eq. 4 this differs in four ways: the column norm enters squared, not to the first power; the magnitude factor is $(o/\tau-1)^2$, which is zero for a channel sitting at threshold, where Eq. 4 gives it weight $\lVert\mathbf W_{:,c}\rVert_2$; there is a frequency factor $n_c$ that Eq. 4 lacks, so a channel hit by one token and a channel hit in a third of all sequences get the same weight; and the layer scale $(\tau^{(l)})^2$ is dropped, so layers with different activation scales are summed as if comparable.

**Weight-side error, the case the experiments are in.** AWQ and GPTQ quantize weights and leave activations in floating point (`AWQ.md`, `GPTQ.md`). The error is then

$$\lVert(\mathbf W-\hat{\mathbf W})\mathbf X\rVert_F^2=\operatorname{tr}\bigl(\Delta\mathbf W\,\mathbf X\mathbf X^\top\Delta\mathbf W^\top\bigr)=\sum_c\lVert\Delta\mathbf W_{:,c}\rVert_2^2\,\lVert\mathbf X_{c,:}\rVert_2^2+\sum_{c\ne c'}\langle\Delta\mathbf W_{:,c},\Delta\mathbf W_{:,c'}\rangle\,\langle\mathbf X_{c,:},\mathbf X_{c',:}\rangle .$$

The per-channel term is the squared norm of the weight-error column times the activation energy on the evaluation data. This is OWQ's column sensitivity $\lambda_c\lVert\Delta\mathbf W_{:,c}\rVert_2^2$ with $\lambda_c=H_{cc}$ (OWQ Eq. 6, p.4; `OWQ.md`). The norm of the weight column itself does not appear. Nothing is clipped: there is no activation range to underestimate. What a missing outlier sample changes is the second-moment statistic: one token at $120\sigma$ adds as much to $\lVert\mathbf X_{c,:}\rVert_2^2$ as 14,400 tokens at $1\sigma$.

**Why Prop. 3.3 cannot select the weight.** Eq. 6 is defined with the factor $\lVert\mathbf W_{:,c}\rVert_2$ and (M2) is defined with the ratio $o/\tau$; the proposition is those two definitions multiplied together. Any weight of the form $g(\mathbf W_{:,c})\,h(o_c,\tau)$ is the tight bound for the surrogate built from $g$ and $h$. Both ablation variants in Table 6 are covered by the same argument with one factor set to 1. The proposition is correct and carries no information about which weighting is right; only Table 6 bears on that.

**Terminology.** [FROM MEMORY] Classical weighted set cover (Chvatal, the paper's [4]) asks for a minimum-cost family of sets that covers every element, and greedy gives a logarithmic factor. Eq. 5 is weighted maximum coverage: weights on elements, a cardinality budget on sets, no requirement to cover everything. The (1 - 1/e) result belongs to the latter. The title and Sec. 1 use the former name for the latter problem.

## Algorithm

**Profiling, once per model, on GPU (pp.5-6).**

```
input: FP16 model, pool P = {s_1..s_N} (N = 10,000 sequences of 2048 tokens)
run one FP16 forward pass over P
record |X^(l)_{c,s_i}| for every layer l, channel c, sample s_i
tau^(l) <- mu^(l) + 6 sigma^(l)                      # per layer, from pool activations
C       <- {(l,c) : |X^(l)_{c,s_i}| > tau^(l) for at least one i}
M[i,(l,c)]  <- 1 if |X^(l)_{c,s_i}| > tau^(l) else 0  # N x |C|, Eq. 8
w[l,c]      <- (o_c^(l,ref) / tau^(l))^2 * ||W^(l)[:,c]||_2   # Eq. 4
Mw[i,(l,c)] <- M[i,(l,c)] * w[l,c]
```

**Selection, CPU only (Algorithm 1, p.6).**

```
input: P, Mw, budget K
S <- {} ; covered <- zeros(|C|)
for k = 1..K:
    for each s_i in P \ S:
        gain_i <- sum of Mw[i,j] over j with covered[j] = 0
    s* <- argmax gain_i
    S <- S + {s*}
    covered[j] <- 1 for every j with M[s*,j] = 1
return S
```

**Adaptive threshold variant (Algorithm 2, App. H, p.14). Never evaluated in the paper.**

```
S0 <- CoverCal(P, tau0 = 6 sigma, K)
f_hat <- PTQ(f, S0)
for each layer l:
    eps^(l) <- || W^(l) X^(l) - W_hat^(l) X^(l) ||_F
    if eps^(l) > median over layers of eps + 2 sigma_eps:
        tau^(l) <- 4 sigma
S1 <- CoverCal(P, {tau^(l)}, K)
return S1
```

**Cost as given.**

- Selection time $O(K\cdot N\cdot\lvert\mathcal C\rvert)$, under ten seconds on a CPU for the pool sizes and budgets used (p.6; Sec. 7, p.9).
- Profiling: about 15 minutes on one A100 for a 7B model, N = 10,000 sequences of length 2048 (p.6). Table 8 (p.13) repeats this for LLaMA-3-8B at K = 128: offline profiling, 1x A100, about 15 min; greedy selection, CPU only, under 10 s.
- The matrices depend on the model but not on the task or the budget, so one profiling pass serves every K (p.6). It must be redone for each model.
- App. F (p.13) attributes the selection cost to sparse-matrix aggregation over the cached coverage matrix.
- Memory and storage: not reported. Calibration cost to the backend is unchanged: K sequences. PTQ wall-clock is not reported.

**Sizes, computed from the printed counts (mine).** One scalar per (sample, layer, channel) is $10{,}000\times131{,}072\approx1.3\times10^{9}$ values for the 7B and 8B models and $10{,}000\times204{,}800\approx2.0\times10^{9}$ for 13B (Table 9 pair counts). Dense $\mathbf M$ at $6\sigma$ on LLaMA-3-8B is $10{,}000\times4{,}950\approx5.0\times10^{7}$ entries. The dense operation count at K = 128 is $128\times10{,}000\times4{,}950\approx6.3\times10^{9}$.

**Not specified.**

- How a 2048-token sequence is reduced to one value $X^{(l)}_{c,s}$ per channel (maximum over tokens is the natural guess; mean or last token are possible).
- Which activation tensor. Table 9's pair counts are 131,072 for the three 7B/8B models and 204,800 for 13B; these equal 32 x 4096 and 40 x 5120, the block count times the hidden width [FROM MEMORY for the architecture sizes]. So one hidden-width tensor per block is profiled, not the input of every linear layer; the wider MLP intermediate activations are not counted.
- Which weight matrix supplies $\mathbf W^{(l)}_{:,c}$. A block has several linear layers reading the hidden state; Eq. 1 and Eq. 4 speak of one matrix per layer.
- Whether $\mu^{(l)},\sigma^{(l)}$ are taken over signed values or magnitudes, and over which axes.
- Tie-breaking in the argmax, and behaviour once every gain is zero.
- In Algorithm 2, which data $\mathbf X^{(l)}$ the error is measured on, and how $\sigma_\epsilon$ is defined.

## Experimental setup

- **Models (p.6)**: LLaMA-2-7B, LLaMA-2-13B, LLaMA-3-8B, Mistral-7B-v0.3, described as spanning different outlier regimes. The 13B model appears only in Table 3.
- **Bit width**: INT4 only (p.15).
- **Tensors quantized**: weights, by implication of the backends. The paper never states the activation precision; nothing in it quantizes activations or the KV cache. The KV cache is mentioned only in related work (p.2).
- **Backends and granularity (pp.6-7)**: AWQ at INT4, group size 128; GPTQ at INT4, group size 128. Not stated: implementation or library, symmetric or asymmetric grid, AWQ search grid and clipping settings, GPTQ damping, block size and column ordering, which modules are quantized.
- **Candidate pool (p.7)**: N = 10,000 sequences of length 2048 from RedPajama. The same pool is the reference pool for thresholds and weights (p.4).
- **Budgets (p.7)**: K in {32, 64, 128, 256}. Every table is at K = 128 except Table 5.
- **Calibration baselines (p.7)**: Random, uniform sampling from C4, averaged over five seeds; Max-PPL, the samples with highest FP16 perplexity; Max-ActVar, the samples with highest activation variance across layers; Stratified, a set matched to the pool's global activation-magnitude distribution. No formula is given for the last two. The source pool for Max-PPL, Max-ActVar and Stratified is not stated; the wording implies the RedPajama pool. If so, Random is the only method drawn from a different corpus.
- **Evaluation (p.7)**: MMLU 5-shot, ARC-Challenge 25-shot, HellaSwag 10-shot, WinoGrande 5-shot, WikiText-2 perplexity. Harness, splits, prompt templates and perplexity context length are not stated.
- **Seeds**: Tables 1 and 4 say results are averaged over three seeds with per-cell standard deviation below 0.3 (captions, pp.7, 11); the Random baseline is described as five seeds (p.7). What a seed varies is not stated. Tables 2, 3, 5, 6, 7, 10 say nothing about seeds.
- **Provenance of numbers**: all numbers read as the authors' own runs. No value is attributed to another paper. There is no RTN or other data-free row.
- **Methods excluded as baselines (p.3)**: self-calibration [28], because it generates data instead of selecting it; ZipCal [19], described as on a different model family with no public code; COLA [9], described as optimizing an objective not aligned with the metrics used.
- **Hardware**: one A100 for profiling (pp.6, 9, 13); CPU for selection. Hardware for quantization and evaluation is not stated.
- **Grid actually run (mine)**: AWQ x 3 models x 5 calibration methods (Table 1); AWQ x LLaMA-2-13B x 3 methods (Table 3); GPTQ x 3 models x 3 methods (Table 4); budget sweep AWQ x LLaMA-3-8B x 3 methods x 4 budgets, MMLU only (Table 5); two ablations, AWQ x LLaMA-3-8B, MMLU and perplexity (Tables 6, 7). The introduction's summary of three families, two backends, four budgets and five benchmarks (p.2) is not a full grid.

## Results

### Table 1 (p.7): AWQ INT4, K = 128, accuracy (%) and WikiText-2 perplexity

CoverCal rows are bold in the PDF.

| Model | Calibration | MMLU | ARC-C | HellaSwag | WinoGr. | Wiki-PPL |
|---|---|---|---|---|---|---|
| LLaMA-2-7B | FP16 | 46.0 | 53.1 | 78.6 | 72.1 | 5.47 |
| | Random | 44.2 | 51.3 | 77.1 | 70.8 | 5.68 |
| | Max-PPL | 44.5 | 51.0 | 77.0 | 70.5 | 5.71 |
| | Max-ActVar | 44.8 | 51.6 | 77.4 | 71.0 | 5.63 |
| | Stratified | 44.6 | 51.5 | 77.3 | 70.9 | 5.64 |
| | CoverCal | 45.4 | 52.5 | 78.0 | 71.6 | 5.53 |
| LLaMA-3-8B | FP16 | 65.3 | 59.4 | 82.1 | 77.3 | 6.14 |
| | Random | 63.1 | 57.2 | 80.5 | 75.8 | 6.42 |
| | Max-PPL | 63.4 | 57.0 | 80.3 | 75.5 | 6.45 |
| | Max-ActVar | 63.8 | 57.6 | 80.8 | 76.1 | 6.38 |
| | Stratified | 63.5 | 57.4 | 80.7 | 76.0 | 6.39 |
| | CoverCal | 64.6 | 58.7 | 81.5 | 76.9 | 6.22 |
| Mistral-7B | FP16 | 62.5 | 61.2 | 83.3 | 76.8 | 5.25 |
| | Random | 60.8 | 59.5 | 81.9 | 75.4 | 5.48 |
| | Max-PPL | 61.0 | 59.3 | 81.7 | 75.2 | 5.51 |
| | Max-ActVar | 61.3 | 59.8 | 82.1 | 75.6 | 5.44 |
| | Stratified | 61.1 | 59.7 | 82.0 | 75.5 | 5.45 |
| | CoverCal | 62.0 | 60.7 | 82.8 | 76.3 | 5.31 |

Caption (p.7): three seeds, per-cell standard deviation below 0.3, standard error about 0.17, MMLU gap over Random more than three standard errors on every model.

### Table 3 (App. A, p.11): LLaMA-2-13B, AWQ INT4, K = 128

| Calibration | MMLU | ARC-C | HellaSwag | WinoGr. | Wiki-PPL |
|---|---|---|---|---|---|
| FP16 | 55.0 | 59.4 | 82.1 | 76.0 | 4.88 |
| Random | 53.5 | 57.8 | 80.8 | 74.7 | 5.08 |
| Max-ActVar | 54.0 | 58.2 | 81.1 | 75.0 | 5.03 |
| CoverCal | 54.6 | 58.9 | 81.7 | 75.6 | 4.94 |

No Max-PPL or Stratified row, no GPTQ run, no seed statement.

### Table 4 (App. B, p.11): GPTQ INT4, K = 128, three seeds

| Model | Calibration | MMLU | ARC-C | HellaSwag | WinoGr. | Wiki-PPL |
|---|---|---|---|---|---|---|
| LLaMA-2-7B | Random | 43.8 | 50.7 | 76.5 | 70.2 | 5.78 |
| | Max-ActVar | 44.3 | 51.1 | 76.9 | 70.6 | 5.72 |
| | CoverCal | 45.0 | 52.0 | 77.6 | 71.3 | 5.58 |
| LLaMA-3-8B | Random | 62.5 | 56.8 | 79.9 | 75.2 | 6.53 |
| | Max-ActVar | 63.2 | 57.1 | 80.3 | 75.7 | 6.46 |
| | CoverCal | 64.1 | 58.2 | 81.1 | 76.5 | 6.28 |
| Mistral-7B | Random | 60.2 | 59.0 | 81.3 | 74.9 | 5.57 |
| | Max-ActVar | 60.8 | 59.4 | 81.7 | 75.3 | 5.51 |
| | CoverCal | 61.6 | 60.3 | 82.4 | 76.0 | 5.36 |

Max-PPL and Stratified are not shown; the caption says they fall between Random and Max-ActVar. FP16 rows are not repeated (use Table 1).

### Table 5 and Figure 1 (App. C, p.12): MMLU (%) against budget, LLaMA-3-8B, AWQ INT4

| Method | K = 32 | K = 64 | K = 128 | K = 256 |
|---|---|---|---|---|
| FP16 | 65.3 | 65.3 | 65.3 | 65.3 |
| Random | 61.2 | 62.1 | 63.1 | 63.8 |
| Max-ActVar | 61.8 | 62.7 | 63.8 | 64.1 |
| CoverCal | 63.0 | 64.0 | 64.6 | 64.9 |

(The PDF prints 65.3 once, spanning the row.) Figure 1 plots the same twelve points plus the FP16 line; x ticks 32, 64, 128, 256 on a linear axis, y ticks 62, 64, 66. Derived (mine): CoverCal minus Random is 1.8, 1.9, 1.5, 1.1; CoverCal minus Max-ActVar is 1.2, 1.3, 0.8, 0.8; Random gains 2.6 points from K = 32 to K = 256.

### Table 2 (Sec. 6, p.8): outlier-channel coverage at K = 128

| Method | Channel coverage (%) | Weighted coverage (%) |
|---|---|---|
| Random | 16.8 | 14.7 |
| Max-PPL | 9.9 | 8.6 |
| Max-ActVar | 10.4 | 9.7 |
| CoverCal | 26.9 | 24.8 |

The caption and text do not name the model, and Stratified is absent. Coverage is computed on FP16 activations, so no backend is involved. Average pairwise Jaccard similarity between the coverage sets of the selected samples (p.8): Random 0.34, Max-ActVar 0.52, CoverCal 0.11. The text reads Max-ActVar's low coverage as redundancy: its picks reactivate the same channels.

### Table 9 (App. G, p.13): outlier channels at the 6 sigma threshold

| Model | (Layer, channel) pairs | Outlier channels | Fraction |
|---|---|---|---|
| LLaMA-2-7B | 131,072 | 4,230 | 3.2% |
| LLaMA-3-8B | 131,072 | 4,950 | 3.8% |
| Mistral-7B | 131,072 | 3,680 | 2.8% |
| LLaMA-2-13B | 204,800 | 6,120 | 3.0% |

### Table 10 (App. K, p.15): per-layer Frobenius reconstruction error, LLaMA-3-8B, AWQ INT4, random calibration at K = 128

Uncovered: the calibration set does not activate the three most extreme outlier channels of layer 14 (channels 1847, 2903, 4011, activation magnitudes above 120 sigma). Covered: the same set augmented with samples that do.

| Layer group | Uncovered error | Covered error | Share of total (uncovered) | Reduction |
|---|---|---|---|---|
| Layers 0-7 | 0.42 | 0.41 | 5.8% | 2% |
| Layers 8-13 | 1.18 | 1.15 | 16.3% | 3% |
| Layer 14 | 4.44 | 0.22 | 61.3% | 95% |
| Layers 15-23 | 0.87 | 0.85 | 12.0% | 2% |
| Layers 24-31 | 0.33 | 0.32 | 4.6% | 3% |
| Total | 7.24 | 2.95 | 100% | 59% |

Column sums, shares and reductions all recompute from the printed entries (mine). The paper adds that the error share should not be read as a share of accuracy loss (p.15).

### Table 8 (App. F, p.13): wall-clock, LLaMA-3-8B, N = 10,000, K = 128

| Phase | Hardware | Wall-clock time |
|---|---|---|
| Offline profiling (one-time) | 1x A100 | about 15 min |
| Greedy selection | CPU only | under 10 s |

### Derived: CoverCal minus Random, and share of the Random-to-FP16 gap recovered (mine)

| Backend | Model | MMLU | ARC-C | HellaSwag | WinoGr. | Wiki-PPL |
|---|---|---|---|---|---|---|
| AWQ | LLaMA-2-7B | +1.2 (67%) | +1.2 (67%) | +0.9 (60%) | +0.8 (62%) | -0.15 (71%) |
| AWQ | LLaMA-3-8B | +1.5 (68%) | +1.5 (68%) | +1.0 (63%) | +1.1 (73%) | -0.20 (71%) |
| AWQ | Mistral-7B | +1.2 (71%) | +1.2 (71%) | +0.9 (64%) | +0.9 (64%) | -0.17 (74%) |
| AWQ | LLaMA-2-13B | +1.1 (73%) | +1.1 (69%) | +0.9 (69%) | +0.9 (69%) | -0.14 (70%) |
| GPTQ | LLaMA-2-7B | +1.2 (55%) | +1.3 (54%) | +1.1 (52%) | +1.1 (58%) | -0.20 (65%) |
| GPTQ | LLaMA-3-8B | +1.6 (57%) | +1.4 (54%) | +1.2 (55%) | +1.3 (62%) | -0.25 (64%) |
| GPTQ | Mistral-7B | +1.4 (61%) | +1.3 (59%) | +1.1 (55%) | +1.1 (58%) | -0.21 (66%) |

### Derived: each heuristic minus Random under AWQ, from Table 1 (mine)

| Method | Model | MMLU | ARC-C | HellaSwag | WinoGr. | Wiki-PPL |
|---|---|---|---|---|---|---|
| Max-PPL | LLaMA-2-7B | +0.3 | -0.3 | -0.1 | -0.3 | +0.03 |
| | LLaMA-3-8B | +0.3 | -0.2 | -0.2 | -0.3 | +0.03 |
| | Mistral-7B | +0.2 | -0.2 | -0.2 | -0.2 | +0.03 |
| Max-ActVar | LLaMA-2-7B | +0.6 | +0.3 | +0.3 | +0.2 | -0.05 |
| | LLaMA-3-8B | +0.7 | +0.4 | +0.3 | +0.3 | -0.04 |
| | Mistral-7B | +0.5 | +0.3 | +0.2 | +0.2 | -0.04 |
| Stratified | LLaMA-2-7B | +0.4 | +0.2 | +0.2 | +0.1 | -0.04 |
| | LLaMA-3-8B | +0.4 | +0.2 | +0.2 | +0.2 | -0.03 |
| | Mistral-7B | +0.3 | +0.2 | +0.1 | +0.1 | -0.03 |

GPTQ minus AWQ at the same calibration method (Tables 1 and 4, mine): accuracy is lower by 0.3 to 0.6 in all 36 cells and perplexity higher by 0.05 to 0.11 in all 9.

### Claims in the text checked against the tables (mine)

1. MMLU gain over Random of 1.2 to 1.5 at INT4, K = 128 (abstract, p.1; Sec. 5.1, p.7). Confirmed for the three Table 1 models (1.2, 1.5, 1.2). LLaMA-2-13B is 1.1 (Table 3).
2. Perplexity degradation reduced by 15 to 30% (abstract, p.1). Not reproducible from any pair of rows. Against Random the share of degradation removed is 70 to 74% under AWQ and 64 to 66% under GPTQ (derived table above).
3. CoverCal at K = 64 at or above Random at K = 256 (abstract; Sec. 5.2, p.7). Confirmed, 64.0 against 63.8, for one model, one backend, one metric.
4. CoverCal beats every baseline on every benchmark for every model (p.7). Confirmed in Tables 1, 3 and 4.
5. Perplexity improves by 0.11 to 0.20 (p.7). Against Random it is 0.15 to 0.20; across all four baselines it is 0.10 to 0.23.
6. Max-ActVar yields about half of CoverCal's gain (p.7). True for MMLU (50%, 47%, 42%). On ARC-C, HellaSwag, WinoGrande and perplexity it is 20 to 33%.
7. GPTQ gap over Random of 1.1 to 1.6 MMLU (p.11). Table 4 gives 1.2, 1.6, 1.4.
8. Max-PPL and Stratified fall between Random and Max-ActVar, as under AWQ (Table 4 caption, p.11). Under AWQ, Max-PPL is below Random on ARC-C, HellaSwag, WinoGrande and perplexity for all three models; only MMLU fits the description.
9. Largest gains at the smallest budget (p.7; p.12). The gain over Random peaks at K = 64 (1.9 against 1.8 at K = 32); the gain over Max-ActVar peaks at K = 64 and is flat from 128 to 256.
10. The objective is close to complete at K = 128, which is why CoverCal saturates (pp.7-8). Table 2 puts weighted coverage at 24.8% at K = 128, and Theorem 4.1 caps the optimum at 39.2% (Mathematics, item 2).
11. Random covers most outlier channels by chance at K = 256 (p.8). Table 2 gives Random 16.8% at K = 128. Expected coverage of a uniformly random subset is concave in K for a submodular objective, so the expected value at 256 is at most twice that, 33.6%.
12. Each weight factor contributes about half of the gap from unweighted to full weighting (p.8; Table 6 caption). See Ablations: one factor closes half, the other a sixth.
13. Performance stable across 5 to 7 sigma, with 4 sigma diluting the signal (p.8). See Ablations: 4 sigma scores above 7 sigma on both metrics.
14. Coverage rank order matches accuracy rank order in Tables 1 and 4, and magnitudes track (p.8). False for Random against Max-ActVar on every metric and against Max-PPL on MMLU: coverage ranks Random second, accuracy ranks it last or second to last. See Limitations, Mine, item 2.
15. WinoGrande shows the smallest gains (p.8). It is the strict minimum in one of seven model-backend panels (AWQ LLaMA-2-7B), tied with HellaSwag in four, and above HellaSwag in two.
16. Relative coverage improvement of 60%, 69% weighted (p.8): arithmetic confirmed. Outlier fractions 2.8 to 3.8% (p.13): confirmed.

## Ablations and sensitivity

### Table 6 (App. D, p.12): weighting, LLaMA-3-8B, AWQ INT4, K = 128

| Variant | MMLU | Wiki-PPL |
|---|---|---|
| Unweighted coverage | 64.0 | 6.31 |
| Magnitude-only weighting | 64.3 | 6.26 |
| Weight-sensitivity-only weighting | 64.1 | 6.29 |
| Full weighting (Eq. 4) | 64.6 | 6.22 |

Random at the same setting is 63.1 and 6.42 (Table 1). So unweighted coverage supplies 0.9 of the 1.5 MMLU gain and 0.11 of the 0.20 perplexity gain; the weights add 0.6 and 0.09 (mine). The magnitude factor alone closes 0.3 of the 0.6 (50%) and 0.05 of the 0.09 (56%). The column-norm factor alone closes 0.1 of the 0.6 (17%) and 0.02 of the 0.09 (22%). The text's reading that each factor contributes about half holds for the first and not the second. Every difference among the three weighted variants is at or below 0.5 MMLU, against a stated per-cell standard deviation bound of 0.3 for the main table; this table states no seeds.

### Table 7 (App. D, p.13): threshold, LLaMA-3-8B, AWQ INT4, K = 128

| Threshold | Outlier channels | MMLU | Wiki-PPL |
|---|---|---|---|
| 4 sigma | 12,340 | 64.3 | 6.27 |
| 5 sigma | 7,820 | 64.4 | 6.24 |
| 6 sigma | 4,950 | 64.6 | 6.22 |
| 7 sigma | 2,100 | 64.2 | 6.28 |
| 8 sigma | 890 | 63.7 | 6.35 |

The spread inside the range called stable (5 to 7 sigma) is 0.4 MMLU, as large as the weighting effects in Table 6. The 4 sigma row is better than the 7 sigma row on both metrics, so the table supports flat from 4 to 7 sigma with a drop at 8, not a window centred on 6. Even 8 sigma (890 channels, 63.7) is above Random (63.1) and within 0.1 of Max-ActVar (63.8) from Table 1.

### Budget (Table 5, p.12)

Reported above. The paper's reading: gains concentrate at small K because random sampling misses outlier channels there, and CoverCal flattens near K = 128 because coverage is nearly complete (pp.7-8). The second half is contradicted by Table 2 (claim 10 above).

### Regime statements (Sec. 5.3, p.8)

- On Mistral-7B with GPTQ at K = 256 the MMLU gap is said to shrink to 0.4. No table contains this configuration.
- Smallest gains on WinoGrande: partly true (claim 15 above).

### Adaptive threshold (App. H, p.14)

No experiment. The paper expects it to matter at lower bit widths (pp.6, 15).

### Qualitative analysis (App. E, pp.12-13)

Stated without any table, figure or count: code-heavy text activates outliers in early attention layers, multilingual text in middle layers, mathematical notation in later layers; domain variety in the selected set is described as emerging from the objective.

## Limitations

### Stated by the authors

- The 6 sigma threshold is a heuristic; other architectures may need another value (p.15).
- The method assumes outlier channels drive PTQ error, which may weaken for models trained to suppress outliers (p.15).
- Coverage is limited by the pool: a narrow pool may contain no sample that activates a given channel (p.15).
- INT4 only; INT3 and below untested (p.15).
- Guarantees apply to $F$ and to $\mathcal L_{\mathrm{sur}}$, not to Eq. 1 or to accuracy (pp.2, 5, 15).
- (M1) is optimistic, (M2) can overstate, the surrogate ignores cross-channel terms (p.14).
- Frobenius error is a proxy; the 61.3% share is not a share of accuracy loss (p.15).
- The advantage shrinks with budget and is smaller on some tasks (p.8).

### Mine

1. **The mechanism described is not the mechanism of the backends tested.** The failure story is range underestimation followed by clipping at inference (pp.2, 4, 5). That describes a quantizer with a statically calibrated activation range. AWQ and GPTQ at INT4 quantize weights only. GPTQ's grid is the per-row min-max of the weights, fixed before any data is used; calibration enters through $H = 2\mathbf X\mathbf X^\top$ (GPTQ p.6; `GPTQ.md`). AWQ's per-channel statistic is the mean activation magnitude, used to rescale weights (AWQ Eq. 5, p.5; `AWQ.md`); a single extreme token moves a mean over 262,144 tokens very little, though it does enter AWQ's search loss quadratically. Neither backend has a scale that could clip an activation. The paper never tests a setting where its story applies literally.
2. **Coverage does not order methods the way accuracy does.** Table 2: Max-ActVar covers 10.4% (9.7% weighted) and Max-PPL 9.9% (8.6%), both well below Random at 16.8% (14.7%). Table 1: Max-ActVar beats Random on all five metrics for all three models, and Max-PPL beats Random on MMLU for all three. Sec. 6 explains why Max-ActVar trails CoverCal; it does not address why a method with 34 to 38% less coverage than Random is better than Random on every metric. The paper's central empirical statement, that more weighted coverage at fixed budget means better quantization (p.8), is contradicted by its own tables for Max-ActVar against Random on every metric and for Max-PPL against Random on MMLU. Only the CoverCal row fits it.
3. **Coverage is low in absolute terms.** At K = 128 the best method leaves 75% of the weighted outlier mass uncovered, and no 128-subset can leave less than 61% (Mathematics, items 1-2). Yet CoverCal is credited with removing 60 to 74% of the INT4 degradation under AWQ. A 12% reduction in the uncovered mass against a roughly 70% reduction in degradation is not magnitudes tracking.
4. **The Random baseline is drawn from a different corpus.** Random samples come from C4; CoverCal, and by implication the other heuristics, select from a RedPajama pool (p.7). There is no random-from-pool row and no CoverCal-on-C4 row, so corpus and selection rule are confounded in every CoverCal-against-Random number. App. E says the selected samples include code, multilingual text and mathematics, content that C4 web text has little of [FROM MEMORY for the composition of C4]. It is also unstated whether Random's coverage in Table 2 was measured on C4 samples.
5. **Seeds and variance are under-reported.** Three seeds in the captions, five in the text for Random. Greedy selection, Max-PPL and Max-ActVar are deterministic given a pool, and AWQ and GPTQ as usually implemented are deterministic given data [FROM MEMORY], so what the seeds vary for those rows is unknown. Only an upper bound on the standard deviation is given, with no unit for the perplexity column, where 0.3 would exceed every difference between calibration methods.
6. **The baselines are weaker than published numbers for the same nominal setting.** WikiText-2 perplexity, 4-bit weights, group size 128:

   | Source | Method and calibration | Llama-2-7B | Llama-2-13B |
   |---|---|---|---|
   | all three | FP16 | 5.47 | 4.88 |
   | AWQ Table 4 (p.7) | RTN | 5.73 | 4.98 |
   | | GPTQ | 5.69 | 4.98 |
   | | GPTQ-R | 5.63 | 4.99 |
   | | AWQ | 5.60 | 4.97 |
   | OmniQuant Table 1 (p.7) | RTN | 5.72 | 4.98 |
   | | GPTQ | 5.61 | 4.98 |
   | | AWQ | 5.62 | 4.97 |
   | | OmniQuant | 5.58 | 4.95 |
   | this paper, Tables 1, 3, 4 | AWQ, Random | 5.68 | 5.08 |
   | | AWQ, CoverCal | 5.53 | 4.94 |
   | | GPTQ, Random | 5.78 | not run |
   | | GPTQ, CoverCal | 5.58 | not run |

   The FP16 values agree exactly, so the evaluation protocols are at least nominally the same. This paper's GPTQ with random calibration (5.78) is worse than calibration-free RTN in both other papers (5.73, 5.72). Its AWQ with random calibration on 13B (5.08) is worse than RTN (4.98) by 0.10. Measured against published AWQ, CoverCal's improvement is 0.07 on 7B and 0.03 on 13B, not 0.15 and 0.14. Calibration corpus and implementation differ between papers, so this is not a controlled comparison, but the paper offers no RTN row and no reproduction of a published number to settle it.
7. **Effect sizes are several times those of independent W4 evidence in this project.** See Relation to other work. In brief: a five-draw, five-source study on the same Mistral-7B-v0.3 finds AWQ W4 g128 with C4 loses 0.6, 1.0 and 0.7 points on ARC-C, HellaSwag and WinoGrande, and that swapping C4 for uniformly random tokens changes HellaSwag by 0.0 (`SelfCalibration.md`, Table 12, p.18). Here the same model loses 1.7, 1.4, 1.4 under random C4 calibration and regains 0.9 to 1.2 from sample selection.
8. **Evaluation-set sampling error is ignored.** ARC-Challenge has 1,172 items and WinoGrande 1,267 (counts from `SelfCalibration.md`, Table 5 of that paper, p.15; this paper does not state its splits). Binomial standard errors are about 1.45 and 1.2 points, and one ARC-C item is 0.085 points. Gaps of 0.1 to 0.3 between heuristics are one to four items. CoverCal's gains of 0.8 to 1.5 are near one binomial standard error on those two tasks. No paired test is reported. For MMLU (about 14,042 test items [FROM MEMORY]) and HellaSwag (10,042) the binomial standard error is about 0.4.
9. **The abstract's perplexity claim does not match the tables** (claim 2 above).
10. **Ablation claims overreach** (Ablations). The column-norm factor is credited with half the weighting gain and delivers a sixth; the threshold window is drawn narrower than the table supports; both ablations are one model, one backend, differences of 0.1 to 0.6, no seed statement.
11. **Numbers with no table behind them.** The Mistral-7B GPTQ K = 256 gap of 0.4 (p.8); everything in App. E; the statement that Max-PPL and Stratified results exist for GPTQ (Table 4 caption).
12. **Sparse grid.** GPTQ is run at K = 128 only and not on 13B. The budget sweep is one model, one backend, MMLU only. 13B has three calibration methods.
13. **Coverage is measured in-sample.** Thresholds, the outlier set, the weights and the selection all come from the same pool (p.4). Table 2 shows that an optimizer of pool coverage attains more pool coverage. There is no measurement of whether the selected set covers the channels that evaluation inputs activate. The outlier set is also defined by a single exceedance anywhere in 10,000 sequences (about $2\times10^{7}$ tokens per channel), so its size depends on the pool size; no pool-size sweep is given.
14. **Table 10 is a constructed single case.** One model, one layer, three channels. The data on which the Frobenius error is evaluated is not stated; it cannot be the uncovered calibration set itself, which by construction lacks the activations in question. The frequency with which random 128-sample draws miss those three channels is not reported. No accuracy or perplexity is given for the covered and uncovered models. There is also a tension with the variance claim: if missing the channels is a matter of chance, random draws should split into covered and uncovered cases with very different error, which a per-cell standard deviation below 0.3 does not suggest; if missing them is near-certain, the samples that activate them are a few in ten thousand, and the phenomenon is about rare inputs.
15. **The surrogate result is circular and the weight is not derived** (Mathematics). The claim that the weight is fixed by the consistency result (pp.2, 3, 14) does not hold up: the surrogate was written with that weight in it.
16. **Regularities in the tables that I cannot explain from the PDF.** Reported as observations; there are no per-seed values, logs or code to examine.
    - Under AWQ, the drop from FP16 to Random is identical on MMLU and ARC-C in three of four models (1.8/1.8, 2.2/2.2, 1.7/1.7; 13B 1.5/1.6), and CoverCal's gain is identical on the two tasks in all four (1.2/1.2, 1.5/1.5, 1.2/1.2, 1.1/1.1), although the two test sets differ in size by about an order of magnitude (item 8; the MMLU count is [FROM MEMORY]).
    - The offsets between methods are almost the same in every model (derived table): Max-PPL is exactly 0.03 perplexity worse than Random in all three; Stratified is exactly 0.01 worse than Max-ActVar in all three and exactly 0.1 below it on HellaSwag and WinoGrande in all three.
    - The ordering Max-ActVar, Stratified, Random, Max-PPL holds on ARC-C, HellaSwag, WinoGrande and perplexity in all twelve model-metric cells, with adjacent accuracy gaps of 0.1 to 0.3 that are at or below the stated standard-deviation bound.
    - CoverCal recovers a near-constant 60 to 74% of the gap on every metric and model under AWQ.
    - LLaMA-2-13B and LLaMA-3-8B have identical FP16 ARC-C (59.4) and HellaSwag (82.1) (Tables 1, 3).
    - Mistral-7B-v0.3 FP16 perplexity is given as 5.25. In this project PrefixQuant prints 5.32 for Mistral-v0.3-7B (its Table 15, p.18) and DuQuant prints 5.25 for a Mistral-7B whose version our note does not record (its Table D6, p.20).
17. **Cost claims are thin.** Rough check of the profiling time (mine): 10,000 x 2048 is $2.05\times10^{7}$ tokens; in 900 s that is $2.3\times10^{4}$ tokens per second. At about 2 floating-point operations per weight per token, a 7B model needs about $1.4\times10^{10}$ per token, so the pass needs about $3.2\times10^{14}$ per second sustained (about 319 TFLOPS), which is at the A100's nominal peak half-precision rate of 312 TFLOPS [FROM MEMORY for the 312 figure and the 2-per-weight rule]. Real forward passes run well below nominal peak [FROM MEMORY], so 15 minutes looks optimistic by a factor of several unless fewer tokens were processed than stated. This is an estimate, not a measurement. Storage for the activation record, quantization time, and the extra PTQ run that Algorithm 2 needs are not reported.
18. **Algorithm 2 is untested and inconsistently described.** The text says the threshold is lowered for layers whose error exceeds the median (p.6); the box uses the median plus two standard deviations (p.14). The box writes thresholds as 6 sigma and 4 sigma without the mean term used in the main text.
19. **The reference list is unreliable.** I did not audit all 32 entries. Of those I could check against PDFs or notes in this project, six match ([1], [3], [7], [8], [28], [29]), [15] lists six of the ten authors on our AWQ PDF, and eight do not match:
    - [14] gives arXiv:2311.09755 to Klemen and Robnik-Sikonja, and the text builds on that attribution (p.3). The reference list of `CalibrationOutliers.pdf` (pp.10-12) lists that arXiv number under Miles Williams and Nikolaos Aletras.
    - [21] gives arXiv:2405.20835 to Panferov, Borzunov and Ushakov, and the text argues with those names (p.3). The title page of `CalibrationOutliers.pdf` lists Paglieri, Dash, Rocktaschel and Parker-Holder.
    - [19] lists Monaco with Vinzamuri, Choudhary and Reddi. The title page of `ZipCal.pdf` lists Monaco, Cunegatti, Vella and Iacca.
    - [9] lists He with Xiao and Han. The title page of the local copy of arXiv:2510.10618 lists He, Yin, Zhen, Liu, Wu, Zhang, Yuan and Ma.
    - [16] gives SpinQuant twelve authors beginning Liu, Zhao, Iandola, Lai. The title page recorded in `SpinQuant.md` lists nine: Liu, Zhao, Fedorov, Soran, Choudhary, Krishnamoorthi, Chandra, Tian, Blankevoort.
    - [27] (Llama 2) departs from the author list printed in the reference lists of the QuaRot and self-calibration PDFs after the eleventh name.
    - [2] is given as ICLR 2024; two local PDFs cite it in the 2023 NeurIPS proceedings.
    - [6] is titled GPT3.int8(); the paper is LLM.int8() (`LLM-int8.md`).

    The content attributed to [14] and [21] matches the real papers; the names do not. The stated reasons for excluding [19] and [9] as baselines should be read with this in mind (see Relation to other work).
20. **Leakage.** Selection is label-free and uses no benchmark data, so direct test leakage is unlikely. Unchecked: overlap between the RedPajama pool and the WikiText-2 test articles (RedPajama includes a Wikipedia slice [FROM MEMORY]). Coverage statistics are in-sample (item 13).
21. **Narrow evaluation.** Four multiple-choice benchmarks and one perplexity; no generation, code or long-context task; one bit width; weight-only; group size 128 only, the setting where RTN is already close to FP16 (item 6 table).

### Internal inconsistencies and loose ends

- Propositions 3.2 and 3.3 are cited as Theorems 3.2 and 3.3 (pp.4, 5, 6, 14, 15).
- $N$ is the number of calibration columns in Eq. 1 (p.3) and the pool size from Sec. 4 on (p.5).
- App. I cites Eq. 2 for the definition of covering (p.14); the definition is Eq. 3.
- Three seeds (captions) against five seeds for Random (p.7).
- A 7B model in the text (pp.6, 9) against LLaMA-3-8B in Table 8 (p.13) for the same 15-minute figure.
- Table 4's caption calls Random one of the two strongest baselines and in the same sentence places two others above it.
- The paper says the three model families span distinct outlier regimes (p.6) and that the narrow 2.8 to 3.8% range shows outlier structure is stable across models (p.13).
- The ethics statement says the method mitigates subgroup risk by diversifying activation patterns (p.9); nothing in the paper measures subgroup behaviour.

## Relation to other work in this project

- **`AWQ.md` (backend).** AWQ reports robustness to calibration size and source at INT3 on OPT-6.7B (its Fig. 8, p.10): 16 sequences suffice, and a domain mismatch costs 0.5 to 0.6 perplexity. This paper reports the opposite at INT4 on LLaMA-3-8B: Random loses 4.1 MMLU at K = 32 and still 1.5 at K = 256 (Table 5). AWQ's published Llama-2 numbers are better than this paper's Random baseline (Limitations, Mine, item 6). AWQ's scale statistic is a mean of magnitudes, which a single extreme token barely moves; that is a design reason to expect little coverage effect under AWQ.
- **`GPTQ.md` (backend).** GPTQ's grid does not depend on calibration data; only the Hessian does. The paper's premise that calibration sets the quantization scales (p.3) therefore does not hold for one of its two backends as originally specified. The GPTQ paper has no calibration study of its own.
- **`CalibrationOutliers.md` (the paper cited as [21]).** That study finds, at W4A16 g128 with GPTQ and AWQ, that Llama-2 7B, Llama-3 8B and Mistral 7B are not measurably affected by calibration quality, content or language, including calibration on random punctuation (its Sec. 4.1-4.3, pp.4-6; bar charts only, no numbers in our note). This paper answers that the earlier analysis is aggregate while the failure here is per-channel (p.3). That answers the activation analysis. It does not answer the downstream result: if nonsense calibration costs nothing on these models at W4, a 1.2 to 1.5 point gain from choosing among real-text samples needs an explanation the paper does not give.
- **`SelfCalibration.md` (cited as [28]).** The strongest contrary evidence, because it is the same model and setting with five independent draws per source. Mistral 7B v0.3, W4 g128, 128 x 2048 tokens, zero-shot (its Table 12, p.18):

  | | ARC-C | HellaSwag | WinoGrande |
  |---|---|---|---|
  | Williams et al., uncompressed | 48.7 | 60.9 | 73.6 |
  | Williams et al., AWQ, C4 | 48.1±0.2 | 59.9±0.1 | 72.9±0.2 |
  | Williams et al., AWQ, uniformly random tokens | 48.3±0.2 | 59.9±0.1 | 72.3±0.7 |
  | Williams et al., GPTQ, C4 | 48.0±0.5 | 60.0±0.2 | 73.1±0.5 |
  | this paper, FP16 (few-shot) | 61.2 | 83.3 | 76.8 |
  | this paper, AWQ, Random C4 | 59.5 | 81.9 | 75.4 |
  | this paper, AWQ, CoverCal | 60.7 | 82.8 | 76.3 |
  | this paper, GPTQ, Random C4 | 59.0 | 81.3 | 74.9 |
  | this paper, GPTQ, CoverCal | 60.3 | 82.4 | 76.0 |

  Loss under C4 calibration: 0.6 / 1.0 / 0.7 (AWQ) and 0.7 / 0.9 / 0.5 (GPTQ) there; 1.7 / 1.4 / 1.4 and 2.2 / 2.0 / 1.9 here. The protocols differ (zero-shot there, few-shot here), so the absolute scores are not comparable, but the degradation available to be recovered is 1.4 to 3.8 times as large here, and that study's HellaSwag score under AWQ is the same to 0.1 for every one of five calibration sources including random tokens. Their ten-task mean for AWQ on this model is 67.1±0.0 with C4 against 67.4 uncompressed (its Table 2, p.5).
- **`ZipCal.md` (cited as [19]).** The closest sibling: greedy maximum coverage, there over vocabulary tokens with no model in the loop, here over outlier channels with a profiling pass. ZipCal's motivation is that lexical diversity triggers activation outliers, which it never measures; this paper measures activation coverage directly, which is the new element. ZipCal's W4A16 differences against COLA are inside the printed standard deviations (its Table 3 p.7, Table A1 p.19), its gain over random is under one point on an eleven-task mean with no variance given (its Table 2, p.5), and its sample-count sweep is flat for GPTQ and AWQ (its App. B, p.15, figure only), again opposite to Table 5 here. On the exclusion: the ZipCal PDF in this project (v4, dated after this paper) prints a code link on p.1 and evaluates Llama-3.1-8B with GPTQ and AWQ at W4A16, so the reasons given on p.3 do not hold against the version we have; they may have held against an earlier one. Our ZipCal note also lists data-integrity problems in that paper's appendix tables.
- **COLA (cited as [9]; no note in this project, local text under `ptq/inbox/text/2510.10618`).** Its abstract (p.1) reports that representativeness and diversity in activation space determine calibration quality and proposes a curation framework on that basis. That is an activation-space selection method and the most natural baseline for CoverCal. ZipCal ran it as a baseline with GPTQ and AWQ at W4A16 on overlapping benchmarks (`ZipCal.md`, Sec. 4), so it is runnable in this setting.
- **`FragCal.md`.** Across six models at W4 g128, changing the calibration mixture moves the ten-task mean by -0.03 points for AWQ and -0.07 for GPTQ (its Table 4, p.6), and the whole FP-to-W4 gap is 0.8 points for AWQ and 1.6 for data-free RTN (its Table 2, p.5). Calibration composition matters there mainly at W2 and mainly for iterative methods. FragCal also shows local reconstruction error and task accuracy decoupling (its Table 8, p.9), which bears on how much Table 10 here can say about accuracy.
- **`TaskStratifiedScaling.md`.** Fitted calibration-size exponent of -0.032 pooled, with confidence intervals that include zero, rising in magnitude only at 3 and 2 bits (its Tables 1, 7, 8; Sec. 4.2.2). Size matters little at 4 bits there; Table 5 here shows a 2.6-point swing.
- **`OWQ.md`.** OWQ's column sensitivity is the diagonal term of the weight-side decomposition above. Its Table 7 (p.8) finds activation energy alone nearly as good as the full score and weight-magnitude scores much worse, the same direction as Table 6 here, where the activation factor does more than the column-norm factor.
- **`LLM-int8.md`.** Outlier dimensions there are a handful of persistent feature dimensions defined by absolute magnitude 6 in at least 25% of layers and 6% of positions (p.6). Here 2.8 to 3.8% of all (layer, channel) pairs qualify, defined by a per-layer 6 sigma rule and a single exceedance anywhere in $2\times10^{7}$ tokens. These are different objects: persistent dimensions against sporadic ones.
- **`SmoothQuant.md`.** Static activation quantization with a step and a per-channel maximum estimated from calibration data is the setting in which a missed outlier channel really is clipped. The paper's theory fits that setting and its experiments avoid it.
- **`PrefixQuant.md`.** The largest activations in these models are tied to the first token and a few low-content tokens near the start (its Fig. 1, p.1; outlier-token rule Eq. 3, p.4). Such tokens occur in every sequence, so any calibration set covers the channels they drive. The Jaccard figures here imply a shared core: for equal-size sets, intersection is $2J/(1+J)$ of a set, so two random samples share about half of their covered channels ($J=0.34$) and two CoverCal picks still share about a fifth ($J=0.11$) (mine). Channels in that core cannot distinguish one sample from another.
- **`DuQuant.md`.** Reports massive outliers at the input of the FFN down-projection (its p.3; Figs. I1-I9, pp.27-29). Those intermediate MLP activations are not among the hidden-width channels counted in Table 9 here.
- **`QuaRot.md`, `SpinQuant.md`.** The paper calls rotation methods complementary because calibration is still needed after rotation (p.2). Untested. My expectation: after rotation the outlier channels are spread across dimensions, so the set this method covers should shrink or vanish.
- **What this paper adds.** An explicit submodular formulation of calibration selection over activation events; a direct coverage measurement (Table 2); the observation that a variance-ranked selection is redundant, with a Jaccard number attached; a constructed per-layer error case (Table 10). **What it contradicts.** The size of calibration effects at 4 bits reported by every other calibration study in this project, and published AWQ and GPTQ baselines for Llama-2.

## Open questions and research hooks

1. **Corpus control.** Draw Random from the same RedPajama pool, and run CoverCal on a C4 pool. Report both. This alone decides how much of Table 1 is selection.
2. **Reproduce a published point first.** AWQ INT4 g128 on Llama-2-7B should give about 5.60 and RTN about 5.73 on the same harness. Add an RTN row to every table.
3. **Within-method coverage test.** Draw 200 random 128-subsets of the pool, compute $F(\mathcal S)$ for each, quantize, and regress perplexity on $F$. If coverage is causal the slope is visible without any selection method. Tables 1 and 2 predict no clean relation.
4. **Anti-coverage control.** Select the K samples that minimize weighted coverage. If the hypothesis holds, this set should be clearly worse than Random.
5. **Held-out coverage.** Define thresholds and outlier channels on one half of the pool, select on it, and measure coverage of the channels that the other half and the benchmark prompts activate.
6. **Backend-level mechanism.** For AWQ, log the per-layer scale exponent and clip ratio with and without the covering samples. For GPTQ, log the diagonal of $H$ for the three channels of Table 10 and the resulting weight change. State which of these moves.
7. **Weights from the decomposition.** Compare Eq. 4 with $(o/\tau-1)^2$, with the squared column norm, with a frequency factor $n_c$, and with the OWQ-style score $H_{cc}\lVert\Delta\mathbf W_{:,c}\rVert_2^2$ from an RTN pass. Table 6's differences are 0.1 to 0.6, so this needs at least five seeds and paired evaluation.
8. **Moment matching as the principled objective for GPTQ.** Choose $\mathcal S$ to make $\mathbf X_{\mathcal S}\mathbf X_{\mathcal S}^\top$ close to the pool's second moment per layer. Compare with coverage at equal budget.
9. **A setting where clipping exists.** Static per-channel or per-tensor activation ranges at W4A8 and W8A8. The surrogate applies there directly; if coverage helps anywhere it should be here.
10. **Lower bit widths.** INT3 and INT2 at g128 with AWQ, GPTQ and one iterative method. FragCal predicts calibration effects appear at W2 for iterative methods.
11. **Rotated models.** Count outlier channels at 6 sigma after QuaRot or SpinQuant rotation and rerun selection with GPTQ.
12. **Token-level structure of the extreme channels.** For the three layer-14 channels, record which token positions and token identities exceed 120 sigma and how many pool sequences contain them. If first-token driven, every sample covers them and Table 10's uncovered case cannot arise from random sampling.
13. **Distribution over random draws.** Fifty random 128-sample sets, perplexity for each. A bimodal distribution supports the coverage story; a tight unimodal one does not.
14. **Pool-size dependence.** Rerun with pools of 1,000, 10,000 and 100,000 sequences. Report the outlier-set size, the coverage at K = 128 and the accuracy.
15. **Remove the shared core.** Drop channels covered by more than some fraction of pool samples before selection and check whether results change.
16. **Token budget instead of sequence budget.** Compare 128 x 2048 with 512 x 512 under the same objective.
17. **Evaluate Algorithm 2** at INT3, where the authors expect it to matter.

## Reproducibility

- **Stated hyperparameters**: threshold $\mu^{(l)}+6\sigma^{(l)}$ per layer (p.4); pool of 10,000 sequences x 2048 tokens from RedPajama (p.7); K in {32, 64, 128, 256} (p.7); INT4, group size 128, AWQ and GPTQ (pp.6-7); MMLU 5-shot, ARC-Challenge 25-shot, HellaSwag 10-shot, WinoGrande 5-shot, WikiText-2 perplexity (p.7); Random from C4 (p.7).
- **Seeds**: three per the captions of Tables 1 and 4; five for Random per p.7. No seed values. No per-cell standard deviations, only the bound of 0.3.
- **Code**: none released or promised in the PDF.
- **Runtime**: profiling about 15 minutes on one A100; selection under 10 seconds on CPU (pp.6, 9; Table 8, p.13). Quantization and evaluation time not given.
- **Missing for a reproduction**: token reduction for $X^{(l)}_{c,s}$; which activation tensor and which weight matrix; how $\mu,\sigma$ are computed; tie-breaking; the pool's sampling from RedPajama (subset, seed, tokenizer); the definitions of Max-ActVar and Stratified; AWQ and GPTQ implementations and hyperparameters; sequence length of the C4 samples; evaluation harness, splits and prompts; the model and sample source behind Table 2; the evaluation data for Table 10; how the covering samples in Table 10 were found.
- **Verdict (mine)**: the selection procedure is simple enough to reimplement in a day once the unspecified choices are fixed. The reported numbers cannot be reproduced from the PDF, and three things argue for reproducing before citing: baselines weaker than published values, effect sizes at odds with four other calibration studies in this project, and coverage statistics that do not line up with the accuracy tables.
