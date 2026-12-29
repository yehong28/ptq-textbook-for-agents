# Preserving LLM Capabilities through Calibration Data Curation: From Analysis to Optimization

- **Title check (p.1)**: the title printed on page 1 is the heading above. It matches the paper named in the task (arXiv 2510.10618). The paper calls its method COLA (p.7); `CalibrationCuration` is only the local filename.
- **PDF**: `ptq/inbox/pdf/CalibrationCuration.pdf` (42 pages)
- **Authors (p.1)**: Bowei He (1), Lihao Yin (2), Huiling Zhen (2), Shuqi Liu (2), Han Wu (2), Xiaokun Zhang (1, †), Mingxuan Yuan (2), Chen Ma (1, †). The † is not defined; it marks the two authors whose contact addresses are printed.
- **Affiliations (p.1)**: 1 Department of Computer Science, City University of Hong Kong; 2 Huawei, Hong Kong
- **Venue (p.1 footer)**: 39th Conference on Neural Information Processing Systems (NeurIPS 2025)
- **arXiv stamp (p.1 margin)**: arXiv:2510.10618v1 [cs.CL], 12 Oct 2025
- **Code**: the abstract (p.1) points to it through a hyperlinked word with no printed URL. The URL is printed on p.18 and again in checklist item 5 (p.38): https://github.com/BokwaiHo/COLA.git. The repository was not opened for this note.
- **Funding (p.10)**: Early Career Scheme (CityU 21219323) and General Research Fund (CityU 11220324) of the University Grants Committee; NSFC Young Scientists Fund (9240127); Donation for Research Projects (9220187, 9229164).
- **Relevance to a PTQ chapter**: a calibration-data study plus a data-selection recipe. There is no new quantizer. Quantization is off-the-shelf GPTQ and AWQ at 4 bits (SmoothQuant and FlatQuant appear in one appendix table), and half of every table is pruning. Read "Internal inconsistencies" under Limitations before citing any number from this paper.

## Read coverage

- 42 pages. Read in full: pp.1-9 (Sections 1-5), p.10 (acknowledgments), pp.15-16 (appendix contents) and pp.17-35 (Appendices A-T, Tables 3-17, Figures 7-15). Skimmed: the references (pp.10-14) and the NeurIPS checklist (pp.36-42), where I read all 16 answers and justifications and skimmed the guideline boilerplate.
- Both sources were used. The page-marked text covers all 42 pages. Rendered pages were viewed for pp.1-9 and 16-36: chunks p001-003, p004-006, p007-009, p016-018, p022-024, p025-027, p028-030, p031-033 and p034-036 were opened as PDFs. Chunk p019-021 (16 MB; Figures 7 and 8) was too large for the PDF reader, so its three pages were rendered to PNG locally with the Windows PDF renderer and viewed that way, pages 20 and 21 also as zoomed crops. Figures 2-6 and 9 were also viewed as zoomed crops of local renders. Pages 10-15 and 37-42 were read as text only; they contain no equation, table or figure.
- Equations 1-5 were read from the rendered pages. Tables 1, 2, 4-10, 12, 13 and 15-17 were machine-parsed from the text layer and compared with the rendered pages; Tables 3, 11 and 14 were read from the rendered page. Bold marks were read from the rendered pages and agree with the best value per column recomputed from the numbers.
- Figure 1 (p.2) is a schematic of the compression pipeline with no data. Figures 10-15 (pp.32-35) are text boxes showing example calibration samples.
- Not recoverable: the values of the marks in Figures 2-5 and in the four line panels of Figure 6 (nothing is printed on them), and everything in Figures 7-9 beyond axis ticks and legends. From the figures this note uses only (a) numbers that the prose prints, (b) the ten heat-map cells and four percentage labels printed inside Figure 6, and (c) statements about where a mark lies relative to a labelled gridline, always flagged as gridline readings.
- Absent from the PDF: compression hyperparameters, the candidate-pool size for clustering, the token-aggregation rule for hidden states, seed values, standard deviations or p-values for any result, per-benchmark scores, the Self-Gen configuration, the fine-tuning recipe of Appendix K, the transform behind Figures 7-9, and uncompressed scores for the three larger models.
- No text addressed to an automated reader was found in the PDF.
- [FROM MEMORY] marks anything not in the PDF. "(mine)" marks my own arithmetic, derivations and judgements; they are not statements of the paper. The arithmetic was done by script on the parsed tables.

## Core problem

Post-training pruning and quantization fit their per-layer decisions to a small calibration set, here 128 random 2048-token sequences from a pre-training corpus by default (p.3). The paper's premise (p.2): this choice is usually assumed not to matter (citing Sun et al. 2024a); earlier calibration studies each varied one factor (sample amount, source, sequence length) and measured mostly perplexity and commonsense accuracy; none explained the mechanism or said what optimal calibration data is. Williams and Aletras 2024 and Ji et al. are credited with showing that the source can matter more than the compression method (p.2).

Four questions organise the paper (p.2): Q1, how compositional properties of the calibration set (length, amount, source, format) affect capability preservation; Q2, how domain correspondence (language, subject, reasoning difficulty) does; Q3, what optimal calibration data is; Q4, how to curate it from available sources.

What fails without the method, as the paper presents it:

- Capability-specific damage that perplexity hides. With random WikiText calibration, 4-bit GPTQ on LLaMA3-8B gives perplexity 16.29 and commonsense 65.23 against 15.37 and 65.63 uncompressed, but math 31.22 against 38.98 and code 34.83 against 43.03 (Table 1, p.7; Table 17, p.29).
- Sensitivity to what the calibration text is: source effects said to often exceed the differences between compression methods (p.4); subject-matched calibration raising the matching capability and lowering the others (Table 1, p.7); non-English calibration costing LLaMA3-8B under GPTQ up to 46.4% of its math score (p.6).

Claimed mechanism (p.7): every observed factor is a proxy for two properties of the calibration set in the model's activation space. Representativeness is how well the samples trigger the activation patterns typical of the target domain. Diversity is the breadth of distinct patterns triggered. Optimal calibration data is defined as a curated set that maximises both, with the balance set by deployment requirements (p.7).

Claimed fix (pp.7-8): COLA, a three-stage curation recipe that leaves the compressor untouched. Choose source datasets for the target capabilities, reformat them (length, explicit reasoning chains), then cluster candidate samples by their hidden-state activations in the uncompressed model and keep the sample nearest each cluster centre.

Size of the claimed effect: the paper itself calls the gains modest, around 1 to 2 points over random WikiText (p.9). Against the best competing row the margin in the main table is 0.17 to 0.62 accuracy points (mine, from Table 2), and no variance is printed anywhere.

Appendix P (pp.29-30) argues that calibration curation is a different problem from curating pre-training or fine-tuning data: the capabilities already exist and only need to be preserved, the set is tiny, and its job is to activate patterns in the trained parameters. The paper's analogy is a diagnostic test against a textbook, and it asserts that a few hundred samples covering each sub-category suffice where fine-tuning would need 10K or more (p.30). No experiment backs the sample-count statement.

## Mathematics

The paper has five numbered equations and no theorem, lemma or proof. Checklist item 3 (theory) is answered NA, with the justification that the paper gives no theoretical analysis (pp.36-37). The spectral argument of Appendix E is prose and figures with no formula. Equations 1-3 are on p.8, Eq. 4 on p.17, Eq. 5 on p.24; all five were read from the rendered pages.

Assumptions the method rests on. None is stated as an assumption or tested in isolation; the list is my reading of pp.7-8 and p.19:

- A1. The quality of a calibration set is determined by how well it covers the uncompressed model's activation space, in the two senses of representativeness and diversity (p.7).
- A2. One token-aggregated hidden state per layer, concatenated over layers, describes a sample well enough for that purpose (p.8).
- A3. A Gaussian random projection to 64 dimensions keeps the cluster structure of those descriptors (p.8, p.24).
- A4. Euclidean k-means clusters in the projected space are meaningful units of diversity, and the member nearest a centroid is representative of its cluster (p.8).
- A5. Capabilities map to source datasets through an additive, weighted coverage score (Eq. 1, p.8).
- A6. For the mechanism claim only: frequency bands of FFN weight spectra correspond to capabilities (p.19).

### Layer-wise reconstruction (Eq. 4, p.17)

Appendix B summarises GPTQ, AWQ, SparseGPT and Wanda as one problem per linear layer $l$:

$$\arg\min_{\widehat{\mathbf W}_l}\ \big\|\mathbf W_l\mathbf X_l-\widehat{\mathbf W}_l\mathbf X_l\big\|_F \tag{4}$$

$\mathbf W_l$ are the layer's weights, $\mathbf X_l$ the layer input obtained by running the calibration set $S$ through the model, and $\widehat{\mathbf W}_l$ the compressed weights. $S$ is a subset of a pre-training corpus for general deployment or of a domain dataset for targeted deployment (p.17). The norm is printed unsquared; the minimiser is the same as for the squared norm.

Where the calibration set enters (mine; the paper does not write this step):

$$\big\|(\mathbf W_l-\widehat{\mathbf W}_l)\mathbf X_l\big\|_F^2=\operatorname{tr}\!\Big((\mathbf W_l-\widehat{\mathbf W}_l)\,\mathbf H_l\,(\mathbf W_l-\widehat{\mathbf W}_l)^{\top}\Big),\qquad \mathbf H_l=\mathbf X_l\mathbf X_l^{\top}=\sum_{i\in S}\sum_{t}\mathbf x^{(l)}_{i,t}\,\mathbf x^{(l)\top}_{i,t}$$

with $\mathbf x^{(l)}_{i,t}$ the input to layer $l$ at token $t$ of sample $i$. Consequences:

- Under Eq. 4 the calibration set acts only through the second-moment matrices $\mathbf H_l$. Two sets with the same $\mathbf H_l$ at every layer give the same compressed model. $\mathbf H_l$ is the object GPTQ and SparseGPT work with (`GPTQ.md`). Wanda uses only its diagonal, through the per-channel input norm (formula recorded in `ZipCal.md`). AWQ seeds its scale search with the per-channel mean magnitude and scores candidates with the same reconstruction loss (`AWQ.md`, Eqs. 4-5).
- Representativeness and diversity can therefore matter only by moving $\mathbf H_l$ or those per-channel statistics. The paper never measures either.
- $\mathbf H_l$ is a sum over tokens, so sequence length and sample count enter through the token count and the mix of positions. Whether $\mathbf X_l$ is produced by the uncompressed or the already-compressed prefix is not stated.

### Stage 1: dataset selection (Eq. 1, p.8; Eq. 5, p.24)

$$S=\arg\max_{S\subseteq\mathcal D}\ \sum_{c\in C} w_c\cdot \mathrm{coverage}(S,c) \tag{1}$$

$\mathcal D$ is the pool of available datasets, $C$ the set of target capabilities, $w_c$ the importance weight of capability $c$, and $\mathrm{coverage}(S,c)$ a score of how well dataset $S$ covers $c$ (p.8). Weights are balanced for general deployment and raised for the target capability in targeted deployment; no values are printed (p.24).

Appendix G gives the coverage function said to be used in the experiments:

$$\mathrm{coverage}(S,c)=\alpha\cdot\mathrm{EmbSim}(S,D_c)+(1-\alpha)\cdot\mathrm{KL}\big(P_S\,\|\,P_{D_c}\big),\qquad \alpha=0.6 \tag{5}$$

EmbSim is the average cosine similarity between sentence embeddings of the two datasets and KL the divergence between their token distributions (p.24).

Gaps and problems in Eqs. 1 and 5 as printed (mine):

1. **Sign.** KL divergence is zero for identical distributions and grows with mismatch. Added with a positive weight to a score that is maximised, it rewards token distributions that differ from $D_c$. The surrounding sentence says the score picks sources that match the target domain (p.24), so a minus sign or a similarity transform was presumably intended.
2. **$D_c$ is never defined.** It has to be a reference corpus for capability $c$. If it is the evaluation benchmark, Stage 1 selects on the test set.
3. **No budget and no proportions.** Eq. 1 maximises over subsets of the dataset pool with no size constraint, so a monotone coverage returns the whole pool, and nothing in it yields the mixing proportions reported in Table 15. The symbol $S$ is also the calibration set of Eq. 4.
4. **Scales.** EmbSim lies in $[-1,1]$. KL is unbounded, and infinite where $P_S$ has mass on a token that $D_c$ lacks. No smoothing, tokenizer or embedding model is named, so $\alpha=0.6$ does not define a reproducible trade-off.
5. **Two further definitions of coverage.** Appendix J uses as $\mathrm{coverage}(S,c)$ the relative benchmark score of a model compressed with 32 samples of the candidate dataset (BoolQ, GSM8K, HumanEval), and contrasts it with a full-evaluation coverage used by the original COLA (pp.26-27). The Full Eval rows of Table 12 are identical to the COLA rows of Table 2. If that is what Table 2 used, Stage 1 was driven by scores on the evaluation benchmarks and Eq. 5 was not the operative definition.

### Stage 3: activation-space selection (Eqs. 2-3, p.8)

For each candidate sample $x_i$ a forward pass through the uncompressed model gives

$$\mathbf a_i=\big[\mathbf h_i^1,\mathbf h_i^2,\dots,\mathbf h_i^L\big],$$

where $\mathbf h_i^l$ is called the aggregated hidden-state activation at layer $l$ (p.8). The aggregation over tokens (mean, last token, or other) is not specified. Then

$$\mathbf a'_i=\frac{1}{\sqrt d}\,\mathbf R\,\mathbf a_i,\qquad \{C_1,C_2,\dots,C_k\}=\text{k-means}\big(\{\mathbf a'_1,\mathbf a'_2,\dots,\mathbf a'_n\},k\big) \tag{2}$$

$$x_j^{*}=\arg\min_{x_i\in C_j}\ \big\|\mathbf a'_i-\mu_j\big\|_2 \tag{3}$$

$\mathbf R$ is a $d\times D$ matrix with i.i.d. standard normal entries, $D$ the dimension of $\mathbf a_i$, $d\ll D$, and $\mu_j$ the centroid of cluster $C_j$ (p.8). One sample is kept per cluster, so $k$ is the calibration-set size. Settings: $d=64$, $k=128$ (p.24). The paper's reading: taking a sample from every cluster gives diversity, and nearness to the centroid gives representativeness (p.8). Random projection is justified by efficiency only, citing Bingham and Mannila 2001 (p.8).

What the projection preserves (mine; the underlying fact is the Johnson-Lindenstrauss property, [FROM MEMORY]). For a fixed $\mathbf u\in\mathbb R^{D}$ each coordinate of $\mathbf R\mathbf u$ is $\mathcal N(0,\|\mathbf u\|^2)$, hence

$$\frac{\big\|\tfrac{1}{\sqrt d}\mathbf R\mathbf u\big\|^2}{\|\mathbf u\|^2}\sim\frac{\chi^2_d}{d},\qquad \mathbb E=1,\qquad \text{relative s.d.}=\sqrt{2/d}=0.177\ \text{at}\ d=64 .$$

With $\mathbf u=\mathbf a_i-\mathbf a_{i'}$: squared distances between candidates are unbiased after projection but each carries about 18% relative noise. Assignments of points near a cluster boundary, and the identity of the nearest-to-centroid sample, therefore depend on the draw of $\mathbf R$. The seed of $\mathbf R$ and the k-means initialisation are not reported, and no result is shown for a second draw.

What the selection optimises (mine). k-means minimises $\sum_j\sum_{i\in C_j}\|\mathbf a'_i-\mu_j\|^2$ and Eq. 3 replaces each centroid by its nearest member. That is an approximate k-medoids cover of the candidate pool in projected, token-aggregated activation space. Three consequences:

- Each cluster contributes one sample whatever its size. Dense regions of the pool are under-weighted and sparse regions over-weighted, so the selected set is a cover and not a sample: its $\mathbf H_l$ is not an unbiased estimate of the pool's $\mathbf H_l$. That is the opposite of representativeness in the sampling sense.
- The clustering sees one aggregated vector per sample and layer, while Eq. 4 sees token-level second moments. Two samples with the same aggregate and different token-level covariance are identical to Stage 3 and different to the compressor.
- Stage 3 takes no input from the compressor, bit width or sparsity. For a fixed pool and model it returns one set for all methods. Table 15 nevertheless reports different source proportions per compression method, which can only come from Stage 1.

Dimension (mine): with one hidden-state vector per layer, $D=L\,d_{\text{model}}$. The paper gives $L=32$ for LLaMA3-8B (p.19). With a hidden size of 4096 [FROM MEMORY], $D=131{,}072$, $\mathbf R$ has $8.4\times10^{6}$ entries (32 MiB in float32), and the unprojected $\mathbf a_i$ cost about 4.9 GiB per 10,000 candidates.

### Spectral mechanism (Appendix E, pp.19-22): no formula

The paper Fourier-transforms the feed-forward (FFN) weights of each of the 32 layers of LLaMA3-8B before and after 4-bit GPTQ, and splits a normalised frequency axis into low (0-0.2), mid (0.2-0.6) and high (0.6-1.0) bands. It assigns the bands to language modelling, to common knowledge and pattern recognition, and to specialised reasoning such as math and code (p.19). It plots log magnitude (Fig. 7, p.20), the ratio of compressed to original magnitude (Fig. 8, p.21) and the normalised energy per band (Fig. 9, p.22) for the original model, COLA calibration and random calibration. No equation defines the transform: which FFN matrix, along which axis, how a matrix becomes one spectrum and how frequency is normalised are all unstated. The band-to-capability assignment is asserted. The only citations in the passage are a random-matrix textbook (Bai and Silverstein 2010) for spectral analysis and Dai et al. 2022 for FFNs storing knowledge (p.19).

A formalisation that makes the claims checkable (mine). For a real sequence $\mathbf w\in\mathbb R^{N}$ with discrete Fourier transform $\hat w_m$ and normalised frequency $f=m/(N/2)\in[0,1]$, the three plotted quantities would be $\log|\hat w_m|$, the ratio $r_m=|\hat w^{q}_m|/|\hat w_m|$, and the band share

$$s_B(\mathbf w)=\frac{\sum_{m\in B}|\hat w_m|^2}{\sum_{m}|\hat w_m|^2}=\frac{\|P_B\mathbf w\|^2}{\|\mathbf w\|^2},$$

with $P_B$ the orthogonal projector onto the bins of band $B$ (Parseval). Three observations (mine):

1. **No canonical axis.** Permuting the hidden units of an FFN (rows of the up-projection together with the matching columns of the down-projection), or permuting the residual-stream coordinates consistently in all layers, leaves the network function unchanged and changes any Fourier transform taken along that index. Frequency along a weight index has no functional meaning unless the index has an order, and the paper gives none.
2. **A bound on how far quantization can move a band share.** Write $\hat{\mathbf w}=\mathbf w+\mathbf e$ and $\rho=\|\mathbf e\|/\|\mathbf w\|$. Since $\|P_B\hat{\mathbf w}\|\ge\|P_B\mathbf w\|-\|\mathbf e\|$ and $\|\hat{\mathbf w}\|\le\|\mathbf w\|+\|\mathbf e\|$,

   $$\sqrt{s_B(\hat{\mathbf w})}\ \ge\ \frac{\sqrt{s_B(\mathbf w)}-\rho}{1+\rho},\qquad\text{so}\qquad \rho\ \ge\ \frac{\sqrt{s_B(\mathbf w)}-\sqrt{s_B(\hat{\mathbf w})}}{1+\sqrt{s_B(\hat{\mathbf w})}} .$$

   Lowering a share from 0.40 to 0.30 needs $\rho\ge0.055$, to 0.20 needs $\rho\ge0.128$, and to 0.10 needs $\rho\ge0.240$. These are best cases in which all the error lies in the band and is exactly anti-aligned with the weights. If instead $\mathbf e$ is uncorrelated with $\mathbf w$ and spectrally flat, the expected share is $(s_B+b\rho^2)/(1+\rho^2)$ with $b$ the width of the band, which leaves a flat spectrum ($s_B=b$) unchanged. In Fig. 9 the Original curve lies between the 0.30 and 0.45 gridlines in the high band, the COLA curve between 0.20 and 0.35, and the Random curve mostly between 0.10 and 0.20 (gridline readings, not printed values). A relative weight error of 13 to 24% concentrated in one band is not what 4-bit rounding produces; a 16-level uniform grid spanning a few standard deviations gives $\rho$ of roughly 0.1 to 0.15, spread over all frequencies (rough estimate, mine).
3. **The Original curves look like a flat spectrum.** They lie between the 0.15 and 0.30 gridlines in the low band and between 0.30 and 0.45 in both the mid and high bands, that is, near the band widths 0.2, 0.4, 0.4. A flat spectrum is what a transform along an unordered index gives, and it carries no band structure for the capability reading to rest on.

How Figures 7-9 look as rendered is described under Results; they do not support the prose reading.

## Algorithm

The paper has no algorithm box. Reconstructed from Sec. 4.2 (pp.7-8), Appendix G (p.24), Appendix J (pp.26-27) and Appendix Q (p.30):

```
input: pool D of source datasets; target capabilities C with weights w_c; uncompressed model M;
       k = 128 final samples, d = 64 projection dimension, sequence length 2048 (typical)

Stage 1  dataset selection                                   (p.8, Eq. 1; p.24, Eq. 5; pp.26-27)
    score candidate datasets with sum_c w_c * coverage(S, c)
    general deployment : balanced w_c; a mixture of WikiText, C4 and SlimPajama       (p.8, p.30)
    targeted deployment: raised w_c for the target; domain data (MathQA, CodeQA, CommonsenseQA)
    also fixed here: language (match the deployment language) and reasoning difficulty
                     (mixed for general use, hard for specialised reasoning)          (p.8)

Stage 2  dataset processing                                  (p.8, p.30)
    cut into sequences of the chosen length (2048 typical; 512-1024 suggested for AWQ)
    drop samples shorter than 256 tokens                                              (p.30)
    prefer samples with reasoning chains; rewrite passages with implicit reasoning as
    question-answer pairs with explicit intermediate steps        # tool not stated

Stage 3  sample selection                                    (p.8, Eqs. 2-3)
    for each candidate x_i, i = 1..n:
        a_i  <- [h_i^1 .. h_i^L] from a forward pass of M        # token aggregation not stated
        a'_i <- R a_i / sqrt(d),  R ~ N(0,1)^(d x D)
    {C_1..C_k} <- k-means({a'_i}, k)
    for each cluster j: x*_j <- argmin over x_i in C_j of ||a'_i - mu_j||_2
    return {x*_1 .. x*_k}

then run the unchanged compressor (GPTQ, AWQ, SparseGPT, Wanda, ...) on the k samples
```

Proxy variant of Stage 1 (Appendix J, p.26): for each candidate dataset, compress with 32 samples of it, evaluate one benchmark per capability (BoolQ, GSM8K, HumanEval), and use the relative scores as $\mathrm{coverage}(S,c)$.

Cost as reported (Table 14, p.28), averaged over the four compression methods of Table 2:

| | Self-Gen | COLA random projection | COLA K-means | Overall COLA |
|---|---|---|---|---|
| Time, LLaMA3-8B | 2.58 min | 3.62 min | 1.94 min | 6.35 min |
| Time, Qwen2.5-7B | 2.35 min | 3.21 min | 1.80 min | 5.54 min |
| Peak memory, LLaMA3-8B | 6.19 GB | 7.70 GB | 1.52 GB | 7.90 GB |
| Peak memory, Qwen2.5-7B | 5.65 GB | 7.33 GB | 1.26 GB | 7.52 GB |

The paper calls these modest one-time offline costs, far below any training-based compression (p.28). Notes (mine):

- The two listed components sum to 5.56 and 5.01 min, leaving 0.79 and 0.53 min of the overall figure unattributed. COLA takes 2.46 and 2.36 times as long as Self-Gen.
- The candidate-pool size $n$ is not given, and it is not said whether the forward passes over the pool are inside the random-projection figure. An 8B-parameter model in 16-bit floats is about 16 GB, so a 7.70 GB peak cannot include the model; what the memory column measures is not stated.
- Asymptotics (mine; none are given): $n$ forward passes of the full model, $O(n\,d\,D)$ for the projection, $O(n\,k\,d)$ per k-means iteration. The forward passes dominate and grow with the pool. `ZipCal.md` records that a later paper measured COLA's selection at 36 s to 5400 s per calibration category on an 8B model (mean 2443 s), about six times the overall figure above, on different pools.
- The proxy variant adds one compression run and three benchmark evaluations per candidate dataset and per compression method. Its cost is not reported.
- The downstream calibration cost is unchanged: the compressor still receives 128 sequences.

## Experimental setup

- **Models (p.3, p.18)**: LLaMA3-8B-Instruct and Qwen2.5-7B-Instruct, official Hugging Face checkpoints. Appendix H adds LLaMA3.1-70B-Instruct, Qwen2.5-14B-Instruct and Qwen2.5-32B-Instruct for the general scenario only (p.24).
- **Compression (p.3)**: SparseGPT at 50% unstructured sparsity; Wanda with a 4:8 semi-structured pattern; GPTQ and AWQ at 4 bits. Structured pruning is excluded from the main study because its degradation at high ratios is said to be very large (p.3). Appendix I adds RIA (2:4), LLM-Pruner (50%), LLM-Streamline (50%), SmoothQuant (4-bit) and FlatQuant (4-bit) (pp.25-26).
- **Which tensors are quantized**: not stated. The paper says only that the bit number is 4 (p.3). GPTQ and AWQ are weight-only methods in this project's notes (`GPTQ.md`, `AWQ.md`), so W4A16 is the natural reading. For SmoothQuant, which is a W8A8 method in `SmoothQuant.md`, and for FlatQuant, 4-bit is not resolved into weights, activations or KV cache. KV-cache quantization appears only as a related-work mention (p.2). The paper's own description of what calibration data does for quantization (identifying activation dynamic ranges, p.1; min-max and KL statistics, Table 3, p.17) describes static activation-range calibration, which is not how GPTQ or AWQ use the data (mine).
- **Granularity and hyperparameters**: not stated. Group size, per-channel or per-group scales, symmetric or asymmetric grids, clipping, GPTQ damping and block size, and the pruning comparison groups are all missing. Page 18 says the settings follow the original papers and are detailed in Appendix A, but Appendix A (p.17) holds only Table 3, a three-row qualitative comparison (goal, role of calibration data, core method) of pruning and quantization.
- **Calibration data, pre-training sources (p.3, p.17)**: C4 (`allenai/c4`), WikiText (`Salesforce/wikitext`) and SlimPajama (`DKYoon/slimpajama-200k`). Default: 128 randomly sampled sequences of 2048 tokens from one source, except in the length and amount sweeps. Construction (p.17): concatenate the texts with delimiters, tokenize, and cut fixed-length segments at random positions; the pad token defaults to the end-of-sequence token.
- **Calibration data, downstream sources (pp.5-6, p.18)**: CommonsenseQA (`tau/commonsense_qa`), MathQA (`allenai/math_qa`), CodeQA (`lissadesu/code_qa_updated`), Easy2Hard-Bench (`furonghuang-lab/Easy2Hard-Bench`) split by difficulty score into Easy (0-0.33), Medium (0.33-0.67), Hard (0.67-1.0) and a Mixed set, and language subsets of C4. Which Easy2Hard-Bench subsets and how Mixed is composed are not stated.
- **Evaluation (p.3, p.18)**: perplexity on WikiText2 and PTB; commonsense on BoolQ, PIQA, HellaSwag, WinoGrande, ARC-Easy, ARC-Challenge and OpenbookQA; math on GSM8K, MATH (seven subtasks) and Minerva-Math with custom prompts; code on HumanEval and MBPP by pass@1; ARC-Multilingual and HellaSwag-Multilingual only in the language experiment. Math is 4-shot, MBPP 3-shot, everything else 0-shot. Each reported capability score is the average over its benchmarks (p.18); no per-benchmark number is printed. Harness: lm-evaluation-harness v0.4.7. Inference: vLLM 0.7.2 with max tokens 1024, temperature 0.7, top-k 50, top-p 0.7, repetition penalty 1 (p.18).
- **Baselines and where their numbers come from (p.9)**: random samples from WikiText, C4 or SlimPajama, and Self-Gen (the self-generating-then-sampling method of Ji et al.). In the targeted scenario, random samples from the domain dataset and Self-Gen (p.22). Every number is the authors' own run; nothing is copied from other papers. There is no data-free or round-to-nearest row. Uncompressed scores are given only for the two small models (Table 17, p.29).
- **Statistics (p.18)**: each experiment is run five times with different seeds and the average is reported; significance is assessed with two-tailed independent t-tests at p < 0.01. No standard deviation, interval, or per-comparison test result is printed.
- **Hardware and software (p.18)**: a server with 128 Intel Xeon Platinum 8538 CPUs at 2.60 GHz and 8 Nvidia RTX 6000 Ada GPUs with 48 GB each; Ubuntu 22.04, Python 3.11.11.
- **Calibration and test overlap (mine)**: WikiText is both a calibration source and, as WikiText2, one of the two perplexity benchmarks; the split used for calibration is not stated. `GPTQ.md` records the same caveat for C4 in the GPTQ paper.

## Results

### Uncompressed reference (Table 17, p.29)

| Model | Perplexity | Commonsense score | Math score | Code score |
|---|---|---|---|---|
| LLaMA3-8B | 15.37 | 65.63 | 38.98 | 43.03 |
| Qwen2.5-7B | 16.46 | 66.82 | 48.28 | 50.91 |

Distance of the default configuration (random WikiText, 128 × 2048) from these scores (mine, Table 2 minus Table 17), as perplexity / commonsense / math / code:

| Compression | LLaMA3-8B | Qwen2.5-7B |
|---|---|---|
| GPTQ (4-bit) | +0.92 / -0.40 / -7.76 / -8.20 | +0.76 / -0.98 / -12.43 / -16.88 |
| AWQ (4-bit) | +0.49 / -0.37 / -2.52 / -4.32 | +0.90 / -0.40 / -0.94 / +11.19 |
| SparseGPT (50%) | +4.78 / -23.78 / -19.80 / -27.69 | +5.08 / -24.59 / -30.43 / -37.46 |
| Wanda (4:8) | +18.04 / -24.76 / -20.54 / -28.31 | +16.38 / -26.61 / -30.96 / -37.94 |

Two things to carry forward. On Qwen2.5-7B, 4-bit AWQ scores 11.19 points above the uncompressed model on code while 4-bit GPTQ scores 16.88 below it; the paper does not comment on either. And the pruned models' commonsense averages (40.21 to 42.23) are a few points above the chance level of the seven tasks, 35.7% if the usual option counts are assumed ([FROM MEMORY]; mine).

### General deployment (Table 2, p.9)

128 samples per run (Table 15, p.28); 4-bit quantization and 50% or 4:8 pruning. Bold as in the paper: best in column within each block.

| Compression | Calibration data | LLaMA3-8B PPL↓ | CS↑ | Math↑ | Code↑ | Qwen2.5-7B PPL↓ | CS↑ | Math↑ | Code↑ |
|---|---|---|---|---|---|---|---|---|---|
| AWQ (4-bit) | WikiText (random) | 15.86 | 65.26 | 36.46 | 38.71 | 17.36 | 66.42 | 47.34 | 62.10 |
|  | C4 (random) | 15.48 | 66.21 | 37.19 | 39.87 | 17.00 | 67.42 | 48.29 | 63.72 |
|  | SlimPajama (random) | 15.55 | 66.53 | 37.36 | 39.48 | 17.08 | 67.75 | 48.46 | 63.28 |
|  | Self-Gen | 15.59 | 67.08 | 37.51 | 39.75 | 17.12 | 68.04 | 48.66 | 63.67 |
|  | COLA | **15.41** | **67.42** | **37.85** | **40.17** | **16.95** | **68.47** | **49.02** | **64.15** |
| SparseGPT (50%) | WikiText (random) | 20.15 | 41.85 | 19.18 | 15.34 | 21.54 | 42.23 | 17.85 | 13.45 |
|  | C4 (random) | 19.36 | 42.67 | 19.64 | 15.88 | 20.85 | 43.12 | 18.24 | 13.87 |
|  | SlimPajama (random) | 19.58 | 42.81 | 19.78 | 15.77 | 20.98 | 43.29 | 18.37 | 13.80 |
|  | Self-Gen | 19.65 | 43.61 | 19.85 | 15.92 | 21.07 | 43.92 | 18.42 | 13.92 |
|  | COLA | **19.31** | **44.23** | **20.12** | **16.14** | **20.72** | **44.47** | **18.65** | **14.10** |
| Wanda (4:8) | WikiText (random) | 33.41 | 40.87 | 18.44 | 14.72 | 32.84 | 40.21 | 17.32 | 12.97 |
|  | C4 (random) | 32.62 | 41.52 | 18.82 | 15.14 | 32.15 | 40.83 | 17.66 | 13.31 |
|  | SlimPajama (random) | 32.83 | 41.65 | 18.98 | 15.06 | 32.24 | 40.92 | 17.83 | 13.24 |
|  | Self-Gen | 32.87 | 42.61 | 19.07 | 15.28 | 32.32 | 41.82 | 17.87 | 13.42 |
|  | COLA | **32.14** | **43.15** | **19.36** | **15.46** | **31.65** | **42.34** | **18.15** | **13.59** |
| GPTQ (4-bit) | WikiText (random) | 16.29 | 65.23 | 31.22 | 34.83 | 17.22 | 65.84 | 35.85 | 34.03 |
|  | C4 (random) | 15.93 | 66.15 | 31.87 | 35.80 | 16.86 | 66.89 | 36.50 | 34.92 |
|  | SlimPajama (random) | 16.01 | 66.47 | 32.00 | 35.56 | 16.95 | 67.17 | 36.68 | 34.68 |
|  | Self-Gen | 16.03 | 67.14 | 32.22 | 35.91 | 16.98 | 67.74 | 36.89 | 35.02 |
|  | COLA | **15.83** | **67.52** | **32.56** | **36.18** | **16.79** | **68.15** | **37.23** | **35.22** |

The paper's reading (p.9): COLA beats random sampling and Self-Gen on every capability and method; the gains are modest (around 1 to 2 points) but consistent; they are most noticeable for pruning.

Checked against the table (mine):

- COLA is strictly best in all 32 cells. Its gain over random WikiText is 0.62 to 2.38 accuracy points (mean 1.50). Over the best other row it is 0.17 to 0.62 points (mean 0.34) and 0.05 to 0.50 in perplexity (mean 0.18).
- COLA minus random WikiText, LLaMA3-8B / Qwen2.5-7B:

  | Compression | PPL reduction | CS gain | Math gain | Code gain |
  |---|---|---|---|---|
  | AWQ (4-bit) | 0.45 / 0.41 | 2.16 / 2.05 | 1.39 / 1.68 | 1.46 / 2.05 |
  | GPTQ (4-bit) | 0.46 / 0.43 | 2.29 / 2.31 | 1.34 / 1.38 | 1.35 / 1.19 |
  | SparseGPT (50%) | 0.84 / 0.82 | 2.38 / 2.24 | 0.94 / 0.80 | 0.80 / 0.65 |
  | Wanda (4:8) | 1.27 / 1.19 | 2.28 / 2.13 | 0.92 / 0.83 | 0.74 / 0.62 |

  The claim that pruning benefits most holds for perplexity only. Commonsense gains are about the same for all four methods (2.05 to 2.38), and math and code gains are larger for quantization. In relative terms pruning gains more because its baselines are far lower.
- Random WikiText is the strictly worst row in all 32 cells, perplexity included, although WikiText2 is one of the two perplexity benchmarks. The quoted 1 to 2 point gains are therefore measured against the weakest baseline. Among the three random sources the largest spread in any cell is 1.62 points, far smaller than the gap between GPTQ and AWQ on math or code, which sits oddly with the Section 3 claim that source effects often exceed method differences (p.4).
- The ranking of the five rows is almost the same in every block. Commonsense and math: COLA, Self-Gen, SlimPajama, C4, WikiText in 8 of 8 blocks. Perplexity: COLA, C4, SlimPajama, Self-Gen, WikiText in 8 of 8. Code: COLA first and WikiText last in 8 of 8, with Self-Gen and C4 swapping in 2. In Table 9 the full five-way ranking is identical in all 12 blocks for each of the four metrics. Rankings this uniform across pruning and quantization and across 7B to 70B models, built on gaps of a few tenths of a point, cannot be assessed without the missing standard deviations and should be checked against the released code before the numbers are used.

Share of the compression loss that COLA recovers (mine; commonsense under quantization is listed for completeness, its gap being under one point):

| Compression | Model | Metric | Uncompressed (Table 17) | WikiText random | COLA | Share of the gap to uncompressed that COLA closes |
|---|---|---|---|---|---|---|
| GPTQ (4-bit) | LLaMA3-8B | CS | 65.63 | 65.23 | 67.52 | COLA is above uncompressed |
| GPTQ (4-bit) | LLaMA3-8B | Math | 38.98 | 31.22 | 32.56 | 17% |
| GPTQ (4-bit) | LLaMA3-8B | Code | 43.03 | 34.83 | 36.18 | 16% |
| GPTQ (4-bit) | Qwen2.5-7B | CS | 66.82 | 65.84 | 68.15 | COLA is above uncompressed |
| GPTQ (4-bit) | Qwen2.5-7B | Math | 48.28 | 35.85 | 37.23 | 11% |
| GPTQ (4-bit) | Qwen2.5-7B | Code | 50.91 | 34.03 | 35.22 | 7% |
| AWQ (4-bit) | LLaMA3-8B | CS | 65.63 | 65.26 | 67.42 | COLA is above uncompressed |
| AWQ (4-bit) | LLaMA3-8B | Math | 38.98 | 36.46 | 37.85 | 55% |
| AWQ (4-bit) | LLaMA3-8B | Code | 43.03 | 38.71 | 40.17 | 34% |
| AWQ (4-bit) | Qwen2.5-7B | CS | 66.82 | 66.42 | 68.47 | COLA is above uncompressed |
| AWQ (4-bit) | Qwen2.5-7B | Math | 48.28 | 47.34 | 49.02 | COLA is above uncompressed |
| AWQ (4-bit) | Qwen2.5-7B | Code | 50.91 | 62.10 | 64.15 | none to close: the random row is already above uncompressed |
| SparseGPT (50%) | LLaMA3-8B | CS | 65.63 | 41.85 | 44.23 | 10% |
| SparseGPT (50%) | LLaMA3-8B | Math | 38.98 | 19.18 | 20.12 | 5% |
| SparseGPT (50%) | LLaMA3-8B | Code | 43.03 | 15.34 | 16.14 | 3% |
| SparseGPT (50%) | Qwen2.5-7B | CS | 66.82 | 42.23 | 44.47 | 9% |
| SparseGPT (50%) | Qwen2.5-7B | Math | 48.28 | 17.85 | 18.65 | 3% |
| SparseGPT (50%) | Qwen2.5-7B | Code | 50.91 | 13.45 | 14.10 | 2% |
| Wanda (4:8) | LLaMA3-8B | CS | 65.63 | 40.87 | 43.15 | 9% |
| Wanda (4:8) | LLaMA3-8B | Math | 38.98 | 18.44 | 19.36 | 4% |
| Wanda (4:8) | LLaMA3-8B | Code | 43.03 | 14.72 | 15.46 | 3% |
| Wanda (4:8) | Qwen2.5-7B | CS | 66.82 | 40.21 | 42.34 | 8% |
| Wanda (4:8) | Qwen2.5-7B | Math | 48.28 | 17.32 | 18.15 | 3% |
| Wanda (4:8) | Qwen2.5-7B | Code | 50.91 | 12.97 | 13.59 | 2% |

Taking the table at face value, curation recovers about a sixth of GPTQ's math and code loss on LLaMA3-8B, about a tenth on Qwen2.5-7B, and 2 to 10% of the loss from pruning.

### All COLA comparisons at a glance (mine)

| Table (page) | Setting | Cells | COLA strictly best | Accuracy gain over the random row, min / mean / max | Accuracy gain over the best other row, min / mean / max | PPL reduction over the best other row, min / mean / max |
|---|---|---|---|---|---|---|
| Table 2 (p.9) | general, 4 compressors, 2 models | 32 | 32 | 0.62 / 1.50 / 2.38 | 0.17 / 0.34 / 0.62 | 0.05 / 0.18 / 0.50 |
| Table 5 (p.22) | targeted, GPTQ | 24 | 24 | 0.74 / 1.25 / 2.47 | 0.31 / 0.68 / 1.68 | 0.21 / 0.23 / 0.25 |
| Table 6 (p.23) | targeted, AWQ | 24 | 24 | 0.84 / 1.48 / 3.45 | 0.41 / 0.80 / 2.13 | 0.16 / 0.22 / 0.29 |
| Table 7 (p.23) | targeted, Wanda | 24 | 24 | 0.31 / 0.81 / 1.38 | 0.18 / 0.46 / 0.86 | 0.31 / 0.35 / 0.39 |
| Table 8 (p.24) | targeted, SparseGPT | 24 | 24 | 0.44 / 0.92 / 1.51 | 0.27 / 0.51 / 0.89 | 0.28 / 0.33 / 0.37 |
| Table 9 (p.24) | general, 3 larger models | 48 | 48 | 0.90 / 1.75 / 2.54 | 0.24 / 0.42 / 0.58 | 0.11 / 0.20 / 0.38 |
| Table 10 (p.25) | general, 5 other compressors | 40 | 40 | 0.79 / 1.77 / 2.72 | 0.23 / 0.56 / 1.43 | 0.26 / 0.33 / 0.44 |
| Table 13 (p.27) | general, after Alpaca SFT, LLaMA3-8B | 16 | 16 | 1.28 / 1.87 / 2.50 | 0.55 / 0.84 / 1.44 | 0.10 / 0.38 / 0.58 |
| all | | 232 | 232 | | | |

COLA wins every one of the 232 printed comparisons, including off-target capabilities and perplexity in the targeted scenarios. In Tables 5-8 the best other row is always Self-Gen.

### Targeted deployment (Appendix F; Tables 5-8, pp.22-24)

Three scenarios (math, code, commonsense), each compared with random samples of the domain dataset and with Self-Gen. Row labels as printed.

Table 5 (p.22), GPTQ (the caption misspells it as GPQ):

| Deployment | Calibration data | LLaMA3-8B PPL↓ | CS↑ | Math↑ | Code↑ | Qwen2.5-7B PPL↓ | CS↑ | Math↑ | Code↑ |
|---|---|---|---|---|---|---|---|---|---|
| Math | MathQA (random) | 19.87 | 63.21 | 36.92 | 32.18 | 20.14 | 64.36 | 42.36 | 32.41 |
|  | Self-Gen | 19.65 | 63.84 | 37.65 | 32.78 | 19.96 | 64.98 | 43.17 | 32.95 |
|  | COLA | **19.43** | **64.15** | **38.92** | **33.12** | **19.74** | **65.42** | **44.62** | **33.27** |
| Code | CodeQA (random) | 19.34 | 62.84 | 29.75 | 39.26 | 19.58 | 63.78 | 32.61 | 42.85 |
|  | Self-Gen | 19.28 | 63.25 | 30.21 | 40.05 | 19.49 | 64.13 | 33.18 | 43.76 |
|  | COLA | **19.05** | **63.67** | **30.64** | **41.73** | **19.24** | **64.52** | **33.64** | **45.28** |
| Commonsense | CommonseQA (random) | 18.72 | 64.87 | 30.24 | 33.45 | 18.95 | 65.98 | 34.26 | 33.82 |
|  | Self-Gen | 18.65 | 65.32 | 30.65 | 33.92 | 18.83 | 66.57 | 34.75 | 34.24 |
|  | COLA | **18.41** | **65.94** | **31.12** | **34.26** | **18.62** | **67.32** | **35.21** | **34.85** |

Table 6 (p.23), AWQ:

| Deployment | Calibration data | LLaMA3-8B PPL↓ | CS↑ | Math↑ | Code↑ | Qwen2.5-7B PPL↓ | CS↑ | Math↑ | Code↑ |
|---|---|---|---|---|---|---|---|---|---|
| Math | MathQA (random) | 18.41 | 64.15 | 41.85 | 35.89 | 19.25 | 65.38 | 54.42 | 57.21 |
|  | Self-Gen | 18.28 | 64.62 | 42.84 | 36.14 | 19.14 | 65.95 | 55.73 | 57.94 |
|  | COLA | **18.12** | **65.06** | **44.35** | **36.75** | **18.87** | **66.42** | **57.28** | **58.46** |
| Code | CodeQA (random) | 18.26 | 63.92 | 33.42 | 44.62 | 18.95 | 64.97 | 43.85 | 68.73 |
|  | Self-Gen | 18.14 | 64.48 | 33.85 | 45.78 | 18.82 | 65.42 | 44.31 | 70.05 |
|  | COLA | **17.92** | **64.95** | **34.26** | **47.31** | **18.53** | **65.89** | **44.92** | **72.18** |
| Commonsense | CommonseQA (random) | 17.23 | 69.37 | 34.21 | 36.22 | 18.53 | 72.86 | 45.21 | 58.64 |
|  | Self-Gen | 17.15 | 70.16 | 34.58 | 36.74 | 18.40 | 73.54 | 45.78 | 59.26 |
|  | COLA | **16.94** | **70.87** | **35.12** | **37.23** | **18.24** | **74.31** | **46.42** | **59.85** |

Table 7 (p.23), Wanda:

| Deployment | Calibration data | LLaMA3-8B PPL↓ | CS↑ | Math↑ | Code↑ | Qwen2.5-7B PPL↓ | CS↑ | Math↑ | Code↑ |
|---|---|---|---|---|---|---|---|---|---|
| Math | MathQA (random) | 36.82 | 38.75 | 22.94 | 13.86 | 36.21 | 38.42 | 21.74 | 12.15 |
|  | Self-Gen | 36.45 | 39.21 | 23.46 | 14.03 | 35.93 | 38.87 | 22.18 | 12.32 |
|  | COLA | **36.07** | **39.84** | **24.32** | **14.28** | **35.62** | **39.35** | **22.87** | **12.57** |
| Code | CodeQA (random) | 36.15 | 37.94 | 16.21 | 18.52 | 35.92 | 38.06 | 15.26 | 16.82 |
|  | Self-Gen | 35.86 | 38.32 | 16.52 | 18.94 | 35.64 | 38.42 | 15.51 | 17.15 |
|  | COLA | **35.47** | **38.75** | **16.84** | **19.58** | **35.31** | **38.93** | **15.87** | **17.74** |
| Commonsense | CommonseQA (random) | 35.26 | 44.36 | 16.83 | 13.25 | 34.96 | 44.73 | 15.85 | 11.84 |
|  | Self-Gen | 35.02 | 44.95 | 17.12 | 13.41 | 34.72 | 45.24 | 16.07 | 11.97 |
|  | COLA | **34.68** | **45.67** | **17.43** | **13.62** | **34.35** | **45.91** | **16.34** | **12.15** |

Table 8 (p.24), SparseGPT:

| Deployment | Calibration data | LLaMA3-8B PPL↓ | CS↑ | Math↑ | Code↑ | Qwen2.5-7B PPL↓ | CS↑ | Math↑ | Code↑ |
|---|---|---|---|---|---|---|---|---|---|
| Math | MathQA (random) | 23.87 | 39.62 | 23.56 | 14.21 | 24.72 | 40.58 | 22.26 | 12.87 |
|  | Self-Gen | 23.54 | 40.25 | 24.18 | 14.45 | 24.38 | 41.24 | 22.87 | 13.05 |
|  | COLA | **23.21** | **40.94** | **25.07** | **14.78** | **24.05** | **41.87** | **23.64** | **13.32** |
| Code | CodeQA (random) | 23.14 | 38.95 | 16.82 | 19.28 | 24.15 | 40.13 | 15.73 | 17.46 |
|  | Self-Gen | 22.96 | 39.42 | 17.15 | 19.75 | 23.92 | 40.58 | 16.02 | 17.85 |
|  | COLA | **22.65** | **39.87** | **17.48** | **20.42** | **23.64** | **41.12** | **16.35** | **18.41** |
| Commonsense | CommonseQA (random) | 22.42 | 45.23 | 17.45 | 13.76 | 23.85 | 46.82 | 16.24 | 12.31 |
|  | Self-Gen | 22.15 | 45.86 | 17.78 | 13.94 | 23.67 | 47.35 | 16.53 | 12.48 |
|  | COLA | **21.78** | **46.54** | **18.12** | **14.23** | **23.32** | **48.04** | **16.92** | **12.75** |

The paper's reading (p.23): the largest math gains are with AWQ (+2.50 on LLaMA3-8B, 41.85 to 44.35; +2.86 on Qwen2.5-7B, 54.42 to 57.28); the largest code gain is AWQ on Qwen2.5-7B (+3.45, 68.73 to 72.18); gains are said to be particularly noteworthy for pruning, with SparseGPT math +1.51 and +1.38 and code +1.14 and +0.95; COLA beats Self-Gen everywhere; relative gains are similar for the two model families. All seven quoted differences reproduce from the tables.

Notes (mine):

- By the paper's own examples the absolute gains are larger for AWQ than for SparseGPT, so the tables do not support the statement about pruning.
- In every scenario COLA improves all four metrics, off-target capabilities and perplexity included (24 of 24 cells per table). What the candidate pool is in a targeted scenario (the domain dataset alone, or a mixture) is not stated, nor how Self-Gen is seeded there.
- The random rows of Tables 6, 7 and 8 and the math and code rows of Table 5 are copied exactly from Table 1. The commonsense row of Table 5 is not: see Limitations.
- Under AWQ the targeted results exceed the uncompressed model by wide margins, for example Qwen2.5-7B code 72.18 against 50.91 and math 57.28 against 48.28, and LLaMA3-8B commonsense 70.87 against 65.63 (Table 17).

### Larger models (Appendix H; Table 9, p.24)

General scenario only, for resource reasons (p.24). No uncompressed scores are printed for these models.

| Compression | Calibration data | L3.1-70B PPL↓ | CS↑ | Math↑ | Code↑ | Q2.5-14B PPL↓ | CS↑ | Math↑ | Code↑ | Q2.5-32B PPL↓ | CS↑ | Math↑ | Code↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SparseGPT (50%) | WikiText (random) | 14.28 | 48.56 | 36.24 | 31.42 | 16.52 | 45.38 | 24.92 | 18.65 | 13.28 | 47.65 | 28.52 | 22.85 |
|  | C4 (random) | 13.86 | 49.32 | 36.87 | 32.05 | 16.12 | 46.15 | 25.48 | 19.23 | 12.94 | 48.37 | 29.18 | 23.42 |
|  | SlimPajama (random) | 13.95 | 49.58 | 37.12 | 31.84 | 16.24 | 46.29 | 25.62 | 19.14 | 13.02 | 48.54 | 29.34 | 23.26 |
|  | Self-Gen | 13.89 | 50.42 | 37.35 | 32.18 | 16.18 | 47.14 | 25.84 | 19.36 | 12.96 | 49.23 | 29.58 | 23.61 |
|  | COLA | **13.65** | **50.86** | **37.72** | **32.54** | **15.94** | **47.68** | **26.15** | **19.62** | **12.78** | **49.76** | **29.85** | **23.94** |
| Wanda (4:8) | WikiText (random) | 23.64 | 47.42 | 34.85 | 29.63 | 26.45 | 44.26 | 23.56 | 17.82 | 24.63 | 46.34 | 26.94 | 21.63 |
|  | C4 (random) | 23.15 | 48.18 | 35.36 | 30.24 | 25.92 | 44.96 | 24.15 | 18.34 | 24.12 | 47.08 | 27.48 | 22.17 |
|  | SlimPajama (random) | 23.28 | 48.37 | 35.58 | 30.12 | 26.04 | 45.12 | 24.28 | 18.25 | 24.24 | 47.24 | 27.63 | 22.05 |
|  | Self-Gen | 23.18 | 49.22 | 35.86 | 30.43 | 25.96 | 45.95 | 24.46 | 18.48 | 24.15 | 47.94 | 27.84 | 22.36 |
|  | COLA | **22.84** | **49.65** | **36.24** | **30.82** | **25.54** | **46.48** | **24.82** | **18.72** | **23.85** | **48.46** | **28.15** | **22.68** |
| GPTQ (4-bit) | WikiText (random) | 14.92 | 71.36 | 52.54 | 62.46 | 15.36 | 68.42 | 38.65 | 42.35 | 14.58 | 70.24 | 45.62 | 48.65 |
|  | C4 (random) | 14.64 | 72.28 | 53.36 | 63.52 | 15.08 | 69.38 | 39.42 | 43.31 | 14.32 | 71.25 | 46.38 | 49.53 |
|  | SlimPajama (random) | 14.72 | 72.54 | 53.58 | 63.24 | 15.18 | 69.62 | 39.64 | 43.15 | 14.38 | 71.46 | 46.52 | 49.32 |
|  | Self-Gen | 14.68 | 73.18 | 53.82 | 63.74 | 15.12 | 70.26 | 39.94 | 43.68 | 14.34 | 72.05 | 46.84 | 49.85 |
|  | COLA | **14.42** | **73.65** | **54.28** | **64.15** | **14.94** | **70.72** | **40.35** | **43.95** | **14.21** | **72.54** | **47.26** | **50.24** |
| AWQ (4-bit) | WikiText (random) | 14.28 | 71.84 | 56.72 | 67.38 | 15.18 | 69.24 | 52.46 | 67.24 | 14.38 | 70.52 | 58.64 | 71.35 |
|  | C4 (random) | 13.96 | 72.76 | 57.65 | 68.54 | 14.86 | 70.34 | 53.42 | 68.46 | 14.08 | 71.56 | 59.52 | 72.48 |
|  | SlimPajama (random) | 14.05 | 73.12 | 57.84 | 68.32 | 14.95 | 70.58 | 53.68 | 68.25 | 14.15 | 71.82 | 59.76 | 72.24 |
|  | Self-Gen | 13.98 | 73.64 | 58.12 | 68.74 | 14.92 | 71.24 | 53.96 | 68.74 | 14.12 | 72.28 | 60.05 | 72.65 |
|  | COLA | **13.82** | **74.15** | **58.65** | **69.23** | **14.74** | **71.78** | **54.42** | **69.28** | **13.95** | **72.86** | **60.54** | **73.12** |

The paper's reading (p.25): COLA wins everywhere; examples are LLaMA3.1-70B with AWQ, commonsense 74.15 against 71.84 (+2.31), and Qwen2.5-32B with GPTQ, math 47.26 against 45.62 (+1.64); gains are often larger than on the 7B-8B models. Mean gain over random WikiText is 1.75 points here against 1.50 in Table 2 (mine), which supports the last statement on average.

Notes (mine):

- For Qwen2.5-32B, 50% SparseGPT has lower perplexity (13.28 with WikiText) than 4-bit AWQ (14.38) or GPTQ (14.58) while scoring 47.65 on commonsense against 70.52 and 70.24. For LLaMA3.1-70B SparseGPT and AWQ print the same perplexity (14.28) with commonsense 48.56 against 71.84. The paper does not discuss this.
- The paper notes that LLaMA3.1-70B has better perplexity than Qwen2.5-14B and uses it to argue that perplexity does not predict task performance (p.25). In the table the 70B model is better on both, so the example does not show that, and perplexities of models with different tokenizers are not comparable in any case.

### Other compression methods (Appendix I; Table 10, p.25)

| Compression | Calibration data | LLaMA3-8B PPL↓ | CS↑ | Math↑ | Code↑ | Qwen2.5-7B PPL↓ | CS↑ | Math↑ | Code↑ |
|---|---|---|---|---|---|---|---|---|---|
| RIA (2:4) | WikiText (random) | 23.25 | 39.68 | 18.42 | 14.95 | 24.68 | 40.12 | 17.24 | 13.06 |
|  | C4 (random) | 22.73 | 40.32 | 18.85 | 15.36 | 24.12 | 40.85 | 17.68 | 13.45 |
|  | SlimPajama (random) | 22.86 | 40.47 | 18.92 | 15.28 | 24.25 | 41.02 | 17.83 | 13.38 |
|  | Self-Gen | 22.68 | 41.34 | 19.21 | 15.52 | 24.07 | 41.78 | 18.08 | 13.62 |
|  | COLA | **22.24** | **41.95** | **19.58** | **15.84** | **23.68** | **42.34** | **18.36** | **13.85** |
| LLM-Pruner (50%) | WikiText (random) | 19.65 | 42.35 | 20.08 | 16.24 | 20.84 | 42.76 | 18.65 | 14.12 |
|  | C4 (random) | 19.12 | 43.15 | 20.52 | 16.76 | 20.32 | 43.48 | 19.05 | 14.58 |
|  | SlimPajama (random) | 19.28 | 43.32 | 20.65 | 16.65 | 20.46 | 43.65 | 19.18 | 14.52 |
|  | Self-Gen | 19.15 | 44.08 | 20.94 | 16.92 | 20.38 | 44.45 | 19.35 | 14.78 |
|  | COLA | **18.82** | **44.65** | **21.32** | **17.28** | **20.04** | **45.04** | **19.72** | **15.06** |
| LLM-Streamline (50%) | WikiText (random) | 16.68 | 43.53 | 20.41 | 17.65 | 18.03 | 45.17 | 22.34 | 19.53 |
|  | C4 (random) | 16.35 | 44.32 | 21.10 | 18.28 | 17.75 | 45.87 | 23.02 | 20.15 |
|  | SlimPajama (random) | 16.47 | 44.64 | 21.42 | 18.13 | 17.86 | 46.25 | 23.39 | 20.02 |
|  | Self-Gen | 16.33 | 45.18 | 21.81 | 18.54 | 17.64 | 45.81 | 23.70 | 20.73 |
|  | COLA | **15.90** | **46.25** | **22.79** | **19.41** | **17.32** | **47.68** | **24.48** | **21.97** |
| SmoothQuant (4-bit) | WikiText (random) | 16.84 | 64.38 | 33.26 | 36.58 | 17.65 | 65.06 | 38.24 | 36.48 |
|  | C4 (random) | 16.48 | 65.24 | 33.95 | 37.62 | 17.28 | 65.98 | 38.92 | 37.36 |
|  | SlimPajama (random) | 16.56 | 65.48 | 34.12 | 37.34 | 17.36 | 66.24 | 39.15 | 37.18 |
|  | Self-Gen | 16.42 | 66.15 | 34.38 | 37.82 | 17.25 | 66.84 | 39.48 | 37.54 |
|  | COLA | **16.15** | **66.72** | **34.85** | **38.26** | **16.94** | **67.38** | **39.86** | **37.95** |
| FlatQuant (4-bit) | WikiText (random) | 15.64 | 64.82 | 34.52 | 37.25 | 16.85 | 65.62 | 42.65 | 56.48 |
|  | C4 (random) | 15.28 | 65.72 | 35.18 | 38.24 | 16.48 | 66.54 | 43.42 | 57.35 |
|  | SlimPajama (random) | 15.36 | 65.95 | 35.34 | 38.05 | 16.56 | 66.78 | 43.58 | 57.18 |
|  | Self-Gen | 15.24 | 66.42 | 35.62 | 38.48 | 16.42 | 67.35 | 43.82 | 57.62 |
|  | COLA | **14.98** | **66.95** | **36.08** | **38.85** | **16.15** | **67.92** | **44.25** | **58.04** |

The paper's reading (pp.25-26): COLA wins for all five methods; examples are LLM-Pruner commonsense on LLaMA3-8B 44.65 against 42.35 (+2.30) and FlatQuant math on Qwen2.5-7B 44.25 against 42.65 (+1.60); RIA is said to be more calibration-sensitive than SparseGPT on the strength of a +2.27 commonsense gain.

Notes (mine):

- SparseGPT's commonsense gain on LLaMA3-8B in Table 2 is +2.38, larger than RIA's +2.27, so the sensitivity ranking is not supported. The text also calls RIA structured (p.26) while the table labels it with the N:M pattern 2:4, which the paper elsewhere calls semi-structured (p.3).
- LLM-Pruner, which the paper classes as structured (p.2), prints perplexity 19.65 at 50% on LLaMA3-8B, below unstructured SparseGPT at 50% (20.15). LLM-Streamline at 50% prints 16.68. That is hard to square with p.3, where structured pruning is left out of the main study because its degradation at high ratios is said to be very large.
- FlatQuant at 4 bits prints perplexity below the uncompressed model in six cells: C4 15.28, SlimPajama 15.36, Self-Gen 15.24 and COLA 14.98 against 15.37 on LLaMA3-8B; Self-Gen 16.42 and COLA 16.15 against 16.46 on Qwen2.5-7B (Table 17).
- What 4-bit means for SmoothQuant and FlatQuant is not stated. [FROM MEMORY] FlatQuant's own headline setting quantizes weights, activations and KV cache to 4 bits.

### After instruction fine-tuning (Appendix K; Table 13, p.27)

Compressed LLaMA3-8B models are instruction-tuned on Alpaca, then evaluated.

| Compression | Calibration data | PPL↓ | CS↑ | Math↑ | Code↑ |
|---|---|---|---|---|---|
| AWQ (4-bit) | WikiText (random) | 15.73 | 66.67 | 37.92 | 39.78 |
|  | C4 (random) | 15.41 | 67.54 | 38.45 | 40.59 |
|  | SlimPajama (random) | 15.56 | 67.87 | 38.63 | 40.32 |
|  | Self-Gen | 15.55 | 68.29 | 38.90 | 40.64 |
|  | COLA | **15.31** | **68.88** | **39.67** | **41.32** |
| SparseGPT (50%) | WikiText (random) | 19.93 | 42.54 | 19.82 | 15.68 |
|  | C4 (random) | 19.46 | 43.30 | 20.17 | 15.92 |
|  | SlimPajama (random) | 19.41 | 43.23 | 20.35 | 16.09 |
|  | Self-Gen | 19.61 | 43.57 | 19.82 | 16.34 |
|  | COLA | **18.83** | **44.85** | **21.79** | **16.96** |
| Wanda (4:8) | WikiText (random) | 33.21 | 41.76 | 19.15 | 14.91 |
|  | C4 (random) | 32.82 | 41.80 | 19.45 | 15.42 |
|  | SlimPajama (random) | 32.73 | 41.89 | 19.75 | 15.58 |
|  | Self-Gen | 32.83 | 42.97 | 19.92 | 15.25 |
|  | COLA | **32.21** | **43.52** | **20.48** | **16.39** |
| GPTQ (4-bit) | WikiText (random) | 16.26 | 65.89 | 31.69 | 35.31 |
|  | C4 (random) | 15.94 | 66.53 | 32.20 | 36.43 |
|  | SlimPajama (random) | 16.28 | 66.76 | 33.20 | 35.71 |
|  | Self-Gen | 16.29 | 67.35 | 32.92 | 36.28 |
|  | COLA | **15.60** | **68.39** | **34.16** | **37.17** |

The paper's reading (p.27): fine-tuning recovers some capability and COLA stays best. Notes (mine): the fine-tuning recipe is not described at all (which parameters are trained, whether the pruning mask or the integer grid is kept, learning rate, steps). Nine of the 20 rows have at least one metric that is worse than before fine-tuning in Table 2, for example GPTQ with SlimPajama, perplexity 16.01 to 16.28, and SparseGPT with Self-Gen, commonsense 43.61 to 43.57.

### Spectral figures (Appendix E; Figures 7-9, pp.20-22)

All three are for 4-bit GPTQ on LLaMA3-8B. No value is printed on any curve; everything below is how the figures look as rendered (gridline readings where positions are given).

- **Figure 7 (p.20)**: 32 panels, one per layer, log magnitude against normalised frequency with the three bands shaded and three traces (Original, COLA, Random). The traces are dense and noise-like with no visible trend across frequency. Below about 0.6 the Random trace overlays the Original; from 0.6 on the Original becomes visible above the Random trace in most panels. The COLA trace spikes far below the other two across the whole axis.
- **Figure 8 (p.21)**: 32 panels of the compression ratio (axis 0 to 1.4) with a dashed line at the ideal ratio 1.0. The Random trace stays close to 1.0 from frequency 0 to just below 0.6, with excursions above 1.0 in the mid band, then drops abruptly to between roughly the 0.2 and 0.8 ticks for the rest of the axis. The COLA trace is not a smooth curve: it fills a block whose upper and lower edges are flat, at the 1.0 line and about midway between the 0.2 and 0.4 ticks up to frequency 0.6, and at the 0.8 tick and just above the 0.2 tick beyond 0.6, with a short straight ramp joining the two regimes just before 0.6. The edges and the step look the same in all 32 panels.
- **Figure 9 (p.22)**: normalised energy per band against layer index. In the low and mid bands the order from bottom to top is Original, COLA, Random at essentially every layer; in the high band it is reversed. The COLA curve follows the zigzag of the Original curve at a nearly constant offset.

The paper's reading (pp.19, 22): random calibration preserves the low band but distorts the mid band and loses high-frequency energy, especially in layers 25-32; COLA keeps the ratio closer to 1.0 in all bands and tracks the original energy distribution; this is offered as the mechanism for the math and code gains.

Notes (mine):

- In Figure 8 it is the Random trace that hugs the ideal line in the low and mid bands, while the COLA block reaches far below it. The statement that COLA is closer to 1.0 in all bands is not what the figure shows there.
- In Figure 8 both traces change at 0.6, the boundary the authors chose between their mid and high bands, and the COLA trace has flat envelopes that jump at that same boundary in every layer. A ratio of Fourier magnitudes of real weight matrices has no reason to know an analyst's cut-off or to take two fixed levels. The PDF does not say how the traces were computed, so the figure needs the code before it can be used as evidence.
- A single Random run is plotted, yet the text attributes two separate failure modes to it, lack of representativeness (mid band) and lack of diversity (high band). There is no curve for a set that lacks one property and has the other.
- The band-share changes in Figure 9 are far larger than uncorrelated rounding error can produce under a plain Fourier reading, since such error leaves a flat spectrum unchanged. They would need a worst-case, band-concentrated error of 13 to 24% of the weight norm (bound in the Mathematics section).

## Ablations and sensitivity

### The Section 3 exploration (Figures 2-6, pp.3-6)

One factor is varied at a time around the default of 128 × 2048 random samples. These results exist only as plots; the numbers below are the ones printed in the prose. The calibration source behind Figures 2 and 3 is not stated. Figures 5 and 6 plot GPTQ and AWQ only, although the text speaks of all methods.

- **Sequence length (Fig. 2, p.4; text pp.3-4)**: 128, 256, 512, 1024 and 2048 tokens. Stated: math under SparseGPT drops 25.5% at short sequences; code is non-monotonic, with AWQ ranging from 38.71% to 47.53%; pruning is more length-sensitive than quantization; AWQ is robust even at short lengths. The explanations offered (quality of gradient estimates, task-specific context windows) are not tested. As rendered, the largest length effect in the figure is one the text does not mention: the LLaMA-GPTQ perplexity curve starts above the 27.5 gridline at 128 tokens and is below 17.5 from 1024 tokens on, while the other seven curves are nearly flat (gridline reading).
- **Sample amount (Fig. 3, p.4)**: 16, 32, 64, 128 and 256 samples. Stated: LLaMA3-8B with AWQ, code 46.40% at 16 samples and 38.71% at 128; Qwen2.5-7B with GPTQ, code 57.67% at 16 samples and 34.03% at 128; SparseGPT on LLaMA3-8B loses 17.9% of its math score with fewer samples; AWQ is consistent across all capabilities from 16 samples up; returns diminish beyond 64-128 samples. Notes (mine): a 7.69-point swing in AWQ's code score contradicts the consistency claim made in the same paragraph. Both 16-sample values exceed the uncompressed scores of Table 17 (43.03 and 50.91). The explanation given, that more samples add low-quality examples, does not fit independent random draws averaged over five seeds: their expected composition is the same at every sample count, and more samples only reduce the noise in the estimated statistics.
- **Extended ranges (Appendix N; Table 16, p.29)**: AWQ only, model not named; the values sit next to the LLaMA3-8B row of Table 2 (15.86 / 65.26 / 36.46 / 38.71). K is 1024 (p.28).

  | Metric | Context 4K | 8K | 16K | 32K | Samples 0.5K | 1K | 2K | 4K |
  |---|---|---|---|---|---|---|---|---|
  | PPL↓ | 15.85 | 15.91 | 15.86 | 16.03 | 16.38 | 16.26 | 16.52 | 16.57 |
  | CS↑ | 65.20 | 65.11 | 65.12 | 65.08 | 65.43 | 65.39 | 65.39 | 65.25 |
  | Math↑ | 36.51 | 36.42 | 36.30 | 35.96 | 35.40 | 35.21 | 35.32 | 35.18 |
  | Code↑ | 38.96 | 39.40 | 36.95 | 36.22 | 40.21 | 40.05 | 39.67 | 38.82 |

  Stated (p.29): longer contexts and more samples bring no clear benefit and can cost a little. Notes (mine): the sample count used in the context sweep and the sequence length used in the sample sweep are not given. Against that Table 2 row, perplexity with 512 to 4096 samples is 0.40 to 0.71 worse and math 1.06 to 1.28 worse than with 128, which is the wrong direction for a larger random sample of the same source. [FROM MEMORY] LLaMA3-8B has an 8,192-token context window, so 16K and 32K calibration sequences would exceed it if this is that model.
- **Source (Fig. 4, p.5; text pp.4-5)**: C4, WikiText (called Wikipedia in the text) and SlimPajama. Stated: for Qwen2.5-7B, SlimPajama gives 38.98% on math against 35.85% for Wikipedia (8.7% relative); for LLaMA3-8B, C4 gives 44.29% on code against 34.83% (called 19.4% relative; 44.29 / 34.83 is +27.2%, mine); AWQ does best on math with SlimPajama and SparseGPT with Wikipedia. The two Wikipedia values are the GPTQ entries of Table 1. These numbers conflict with Table 2 (see Limitations).
- **Format (Fig. 5, p.5)**: CommonsenseQA as question only (QD), question-answer pairs (Q&A), and question-answer pairs with explicit reasoning chains (Q&A w/ ERC). Stated: the richest format is best for every method; Qwen2.5-7B with AWQ reaches 51.84% on math against 47.34% with pre-training data (+9.5% relative); LLaMA3-8B with GPTQ reaches 68.27% on commonsense against 63.21% for question only (+8.0% relative). As rendered, all four plotted curves improve monotonically from QD to Q&A to ERC on all four metrics, perplexity included. Not stated: where the reasoning chains come from. [FROM MEMORY] CommonsenseQA itself ships no rationales.
- **Language (Fig. 6, p.6)**: English, French, Spanish, Chinese and Japanese subsets of C4. Stated: for LLaMA3-8B with GPTQ, English calibration gives 31.22% on math against 16.72% for Japanese (a 46.4% drop) and 34.83% on code against 13.25% (62.0%); the English-Chinese code gap is 3.8% for Qwen2.5-7B against 54.3% for LLaMA3-8B; on multilingual benchmarks, calibrating in the evaluation language beats calibrating in English. Printed inside the figure: ARC-Multilingual with LLaMA3 and AWQ, matched-language gains of +1.6% (French), +1.1% (Spanish), +1.8% (Chinese), +2.6% (Japanese); HellaSwag-Multilingual with Qwen2.5 and AWQ, English calibration 70.3 / 66.5 / 65.8 / 67.9 / 63.8% and matched calibration 70.3 / 68.4 / 67.6 / 69.7 / 65.9% for English / French / Spanish / Chinese / Japanese. As rendered, LLaMA3-GPTQ perplexity rises from below the 18 gridline with English to above 22 with Chinese and Japanese (gridline reading).

### Subject (Table 1, p.7)

128 × 2048 samples from WikiText or from one subject dataset.

| Compression | Calibration subject | LLaMA3-8B PPL↓ | CS↑ | Math↑ | Code↑ | Qwen2.5-7B PPL↓ | CS↑ | Math↑ | Code↑ |
|---|---|---|---|---|---|---|---|---|---|
| SparseGPT (50%) | WikiText | **20.15** | 41.85 | 19.18 | 15.34 | **21.54** | 42.23 | 17.85 | 13.45 |
|  | CommonsenseQA | 22.42 | **45.23** | 17.45 | 13.76 | 23.85 | **46.82** | 16.24 | 12.31 |
|  | MathQA | 23.87 | 39.62 | **23.56** | 14.21 | 24.72 | 40.58 | **22.26** | 12.87 |
|  | CodeQA | 23.14 | 38.95 | 16.82 | **19.28** | 24.15 | 40.13 | 15.73 | **17.46** |
| Wanda (4:8) | WikiText | **33.41** | 40.87 | 18.44 | 14.72 | **32.84** | 40.21 | 17.32 | 12.97 |
|  | CommonsenseQA | 35.26 | **44.36** | 16.83 | 13.25 | 34.96 | **44.73** | 15.85 | 11.84 |
|  | MathQA | 36.82 | 38.75 | **22.94** | 13.86 | 36.21 | 38.42 | **21.74** | 12.15 |
|  | CodeQA | 36.15 | 37.94 | 16.21 | **18.52** | 35.92 | 38.06 | 15.26 | **16.82** |
| GPTQ (4-bit) | WikiText | **16.29** | 65.23 | 31.22 | 34.83 | **17.22** | 65.84 | 35.85 | 34.03 |
|  | CommonsenseQA | 18.54 | **68.75** | 28.36 | 31.42 | 19.36 | **71.25** | 33.75 | 31.56 |
|  | MathQA | 19.87 | 63.21 | **36.92** | 32.18 | 20.14 | 64.36 | **42.36** | 32.41 |
|  | CodeQA | 19.34 | 62.84 | 29.75 | **39.26** | 19.58 | 63.78 | 32.61 | **42.85** |
| AWQ (4-bit) | WikiText | **15.86** | 65.26 | 36.46 | 38.71 | **17.36** | 66.42 | 47.34 | 62.10 |
|  | CommonsenseQA | 17.23 | **69.37** | 34.21 | 36.22 | 18.53 | **72.86** | 45.21 | 58.64 |
|  | MathQA | 18.41 | 64.15 | **41.85** | 35.89 | 19.25 | 65.38 | **54.42** | 57.21 |
|  | CodeQA | 18.26 | 63.92 | 33.42 | **44.62** | 18.95 | 64.97 | 43.85 | **68.73** |

The pattern is perfectly diagonal (mine): in all eight blocks WikiText has the best perplexity and each subject dataset the best score on its own capability, and all 48 off-subject capability cells are below the WikiText row. The paper concludes that pruning needs closer subject alignment and that quantization may benefit from mixed-subject calibration (p.7); no mixed-subject run is shown in this table.

The summary statistics quoted on p.6 do not all reproduce from the table (mine; the four deltas are GPTQ and AWQ, or SparseGPT and Wanda, each on LLaMA3-8B then Qwen2.5-7B):

| Statement on p.6 | Printed | Recomputed from Table 1 |
|---|---|---|
| MathQA gain in math, quantization | 5.92 points | 6.17 (5.70, 6.51, 5.39, 7.08) |
| MathQA gain in math, pruning | 4.35 points | 4.43 (4.38, 4.41, 4.50, 4.42) |
| CodeQA gain in code, quantization | 7.49 points | 6.45 (4.43, 8.82, 5.91, 6.63) |
| CodeQA gain in code, pruning | 4.28 points | 3.90 (3.94, 4.01, 3.80, 3.85) |
| MathQA perplexity increase, quantization | 2.73 | 2.74 (3.58, 2.92, 2.55, 1.89) |
| MathQA perplexity increase, pruning | 3.52 | 3.42 (3.72, 3.18, 3.41, 3.37) |
| CodeQA relative code gain, SparseGPT, up to | 29.7% | 29.81% (Qwen2.5-7B), 25.68% (LLaMA3-8B) |
| CodeQA relative code gain, AWQ | 17.9% | 15.27% (LLaMA3-8B), 10.68% (Qwen2.5-7B) |

The paper refers to an appendix visualisation of preserved activation pathways (p.7). The appendix has none; its only visualisations are the weight spectra of Figures 7-9.

### Reasoning difficulty (Appendix D; Table 4, p.18)

Relative change in percent against WikiText calibration. For perplexity a positive value is a degradation. Bold as in the paper: best level per column.

| Compression | Difficulty | LLaMA3-8B PPL↓ | CS↑ | Math↑ | Code↑ | Qwen2.5-7B PPL↓ | CS↑ | Math↑ | Code↑ |
|---|---|---|---|---|---|---|---|---|---|
| SparseGPT (50%) | Easy | +5.8 | +2.1 | +1.8 | +0.7 | +4.9 | +2.3 | +1.5 | +0.5 |
|  | Medium | +9.4 | +3.6 | +5.2 | +2.4 | +8.3 | +4.1 | +4.8 | +2.2 |
|  | Hard | +12.1 | **+5.7** | **+8.4** | **+3.5** | +11.5 | **+6.2** | **+7.9** | **+3.2** |
|  | Mixed | **+4.2** | +4.9 | +7.2 | +3.1 | **+3.8** | +5.3 | +6.8 | +2.9 |
| Wanda (4:8) | Easy | +3.6 | +1.9 | +1.5 | +0.6 | +3.2 | +2.2 | +1.2 | +0.4 |
|  | Medium | +6.3 | +3.2 | +4.7 | +2.1 | +5.8 | +3.8 | +4.3 | +1.9 |
|  | Hard | +9.7 | **+5.3** | **+7.8** | **+3.2** | +8.9 | **+5.9** | **+7.4** | **+2.8** |
|  | Mixed | **+2.8** | +4.5 | +6.7 | +2.8 | **+2.4** | +5.0 | +6.3 | +2.5 |
| GPTQ (4-bit) | Easy | +3.4 | +0.7 | +0.9 | +0.5 | +3.2 | +0.8 | +0.7 | +0.4 |
|  | Medium | +5.1 | +1.8 | +4.3 | +1.8 | +4.7 | +2.0 | +3.9 | +1.6 |
|  | Hard | +8.2 | +2.9 | **+7.1** | **+3.0** | +7.8 | +3.2 | **+6.8** | **+2.7** |
|  | Mixed | **+2.1** | **+3.4** | +6.2 | +2.6 | **+1.9** | **+3.6** | +5.9 | +2.3 |
| AWQ (4-bit) | Easy | +2.1 | +0.5 | +0.7 | +0.3 | +1.9 | +0.6 | +0.5 | +0.2 |
|  | Medium | +3.7 | +1.5 | +3.8 | +1.5 | +3.3 | +1.7 | +3.5 | +1.3 |
|  | Hard | +6.8 | +2.5 | **+6.7** | **+2.8** | +6.2 | +2.8 | **+6.2** | **+2.5** |
|  | Mixed | **+1.5** | **+3.1** | +5.8 | +2.4 | **+1.2** | **+3.4** | +5.4 | +2.2 |

Stated (pp.18-19): harder calibration helps reasoning more and hurts perplexity more (Hard: math up to +8.4% and perplexity +12.1% for SparseGPT); Mixed is within 1.5% of Hard on reasoning with a perplexity cost of 1.5-4.2% against 6.2-12.1%; pruning is up to 2.3 times as sensitive as quantization. Checked (mine): all 128 entries are positive, so every tier, Easy included, is reported to beat WikiText on commonsense, math and code and to lose on perplexity. The Mixed perplexity range in the table is 1.2 to 4.2. Hard minus Mixed is 0.8 to 1.2 on math and 0.3 to 0.4 on code; on commonsense Hard is ahead for pruning (+0.8, +0.9) and Mixed ahead for quantization (0.4 to 0.6). The 2.3 factor has no stated definition and I could not reproduce it. Absolute scores are not given.

### COLA-specific checks

- **Source proportions (Appendix M; Table 15, p.28)**, for the Table 2 runs. The caption is a copy of Table 12's caption.

  | Compression | WikiText (%) | C4 (%) | SlimPajama (%) | Total samples |
  |---|---|---|---|---|
  | SparseGPT (50%) | 38 | 35 | 27 | 128 |
  | Wanda (4:8) | 39 | 33 | 28 | 128 |
  | GPTQ (4-bit) | 27 | 44 | 29 | 128 |
  | AWQ (4-bit) | 24 | 45 | 31 | 128 |

  Stated: quantization draws more from C4 because it is said to be especially vulnerable on code; pruning takes a more even mix with a slight WikiText emphasis; moving the ratios by ±10% costs 0.7 to 1.2 points on average across key capabilities (p.28). No table backs the last statement. Notes (mine): the percentages times 128 are not integers (38% is 48.64 samples), so they are rounded. The proportions differ by compression method although Stage 3 never sees the compressor, and they were validated by an ablation on the reported capabilities, so the test benchmarks informed them. Appendix Q (p.30) describes the Stage 1 source data as a balanced mixture.
- **Proxy coverage (Appendix J; Tables 11-12, pp.26-27)**. Correlation between proxy-based and full-evaluation coverage values, averaged over 5 runs (Table 11): commonsense 0.97, math 0.93, code 0.91. End-to-end on LLaMA3-8B (Table 12):

  | Compression | Coverage source | PPL↓ | CS↑ | Math↑ | Code↑ |
  |---|---|---|---|---|---|
  | AWQ (4-bit) | Full Eval | 15.41 | 67.42 | 37.85 | 40.17 |
  | AWQ (4-bit) | Proxy Eval | 15.46 | 67.35 | 37.62 | 40.05 |
  | SparseGPT (50%) | Full Eval | 19.31 | 44.23 | 20.12 | 16.14 |
  | SparseGPT (50%) | Proxy Eval | 19.35 | 44.18 | 20.05 | 16.02 |

  Stated: average gap at most 0.2 points. Recomputed (mine): mean absolute gap 0.09, largest 0.23 (AWQ math). The number of candidate datasets behind each correlation is not given.
- **Scale, compressor and fine-tuning** are covered by Tables 9, 10 and 13 above.

### What is not ablated (mine)

- No run isolates a stage. In particular there is no random draw from the same source mixture as COLA, which is the comparison needed to separate Stage 3 (clustering) from Stage 1 (mixing sources). Every random baseline is single-source.
- No run separates Stage 2 (reformatting into reasoning chains) from selection.
- No sweep of $k$, $d$, the projection seed, the layers included in $\mathbf a_i$, the aggregation rule, or the clustering algorithm.
- No bit width other than 4 and no sparsity other than 50% (stated as a limitation, p.30).

## Limitations

### Stated by the authors (Appendix R, pp.30-31)

1. Model coverage: two LLMs and four compression methods; results may not transfer to smaller models, mixture-of-experts or linear-attention designs (p.30). This predates Appendices H and I, which add three models and five methods.
2. Capability breadth: only language modelling, commonsense, math and code; multimodal understanding, factuality and temporal reasoning are untested (p.30).
3. Compute: only 50% pruning and 4-bit quantization; more aggressive settings may behave differently (p.30).
4. Long-term stability: only immediate post-compression performance is measured (p.31).
5. Generalisability of the framework to other deployment scenarios and newer compressors is unverified (p.31).
6. No theoretical guarantees about optimal calibration data or minimum requirements (p.31).

Elsewhere: larger models are run in the general scenario only (p.24); the proxy experiment covers LLaMA3-8B only (p.27); the extended-range experiment covers AWQ only (p.29). The stated future work is compression-method-specific curation (p.9).

### Mine: internal inconsistencies in the printed numbers

These decide how far any number here can be trusted. Items 1-5 rest on printed numbers; items 6-8 rest on where marks lie relative to gridlines in zoomed renders.

1. **Table 5 against Table 1.** GPTQ with random CommonsenseQA is 18.54 / 68.75 / 28.36 / 31.42 (LLaMA3-8B) and 19.36 / 71.25 / 33.75 / 31.56 (Qwen2.5-7B) in Table 1, and 18.72 / 64.87 / 30.24 / 33.45 and 18.95 / 65.98 / 34.26 / 33.82 in Table 5. The other eleven random rows of Tables 5-8 match Table 1 exactly. Against Table 1's baseline, commonsense-targeted COLA under GPTQ (65.94 and 67.32) is below random CommonsenseQA (68.75 and 71.25), and below every non-WikiText row of the general-purpose Table 2 (66.15 to 67.52 on LLaMA3-8B).
2. **Section 3 prose against Table 2.** For LLaMA3-8B the prose gives 44.29% on code with C4 against 34.83% with Wikipedia (p.5); 34.83 is the GPTQ WikiText entry, and Table 2 prints 35.80 for GPTQ with random C4. For Qwen2.5-7B the prose gives 38.98% on math with SlimPajama against 35.85% (p.5); Table 2 prints 36.68 for GPTQ with random SlimPajama.
3. **Language experiment against Table 2.** The language study uses subsets of C4 and quotes 31.22% math and 34.83% code for English with LLaMA3-8B and GPTQ (p.6). Those are the WikiText values of Tables 1 and 2; the C4 values in Table 2 are 31.87 and 35.80.
4. **Arithmetic in the prose.** The 19.4% relative gain on p.5 is 27.2% from its own two numbers. Of the eight Table 1 summary statistics on p.6, one reproduces exactly, three are within about 0.1, and four miss the table by 0.25 to 2.6 (table under Ablations).
5. **Compressed models above the uncompressed model.** Counting commonsense, math and code cells that exceed Table 17:

   | Table | Cells (CS, Math, Code) | Cells above the uncompressed score | Largest excess |
   |---|---|---|---|
   | Table 1 | 96 | 11 | AWQ (4-bit), CodeQA, Qwen2.5-7B Code: 68.73 vs 50.91 (+17.82) |
   | Table 2 | 120 | 25 | AWQ (4-bit), COLA, Qwen2.5-7B Code: 64.15 vs 50.91 (+13.24) |
   | Table 5 | 54 | 2 | Commonsense, COLA, Qwen2.5-7B CS: 67.32 vs 66.82 (+0.50) |
   | Table 6 | 54 | 24 | Code, COLA, Qwen2.5-7B Code: 72.18 vs 50.91 (+21.27) |
   | Table 7 | 54 | 0 | - |
   | Table 8 | 54 | 0 | - |
   | Table 10 | 150 | 15 | FlatQuant (4-bit), COLA, Qwen2.5-7B Code: 58.04 vs 50.91 (+7.13) |

   Calibration only reweights a reconstruction objective; no weight is trained on a task loss. A 4-bit model that is 11 to 21 points above its full-precision parent on code, or up to 9 points above it on math, after calibrating on 128 sequences needs an explanation, such as a prompt-format or decoding artefact in the uncompressed evaluation. The paper presents Table 17 without comment (p.29).
6. **Pruning rows: Figures 2-4 against Tables 1-2.** Figure 4 plots the same WikiText configuration as the WikiText rows of the tables; Figures 2 (at 2048 tokens) and 3 (at 128 samples) show the same levels.

   | Quantity, WikiText, 128 × 2048 | Figure 4 (gridline reading) | Tables 1-2 (printed) |
   |---|---|---|
   | Commonsense, all four pruning bars | all rise well above the axis floor of 0.50; the lowest ends just below the 0.55 gridline | 40.21 to 42.23 |
   | Math, Qwen2.5-7B, SparseGPT | between 0.3 and 0.4 | 17.85 |
   | Math, Qwen2.5-7B, Wanda | at about the 0.3 gridline | 17.32 |
   | Math, LLaMA3-8B, Wanda | below 0.1 | 18.44 |
   | Code, Qwen2.5-7B, SparseGPT | between 0.2 and 0.4 | 13.45 |
   | Code, Qwen2.5-7B, Wanda | between 0.2 and 0.4 | 12.97 |
   | Code, LLaMA3-8B, Wanda | below 0.2, and under half the SparseGPT bar | 14.72 against SparseGPT 15.34 |
   | Perplexity, Qwen2.5-7B, Wanda | between 20 and 25 | 32.84 |

   The quantization marks at this configuration sit close to the table values. The pruning marks do not, so the figures and the tables cannot both be right for pruning, and I cannot tell which is.
7. **Quantization rows: Figure 4 against Table 2 for C4 and SlimPajama.** The LLaMA3-8B GPTQ perplexity bar is above the 20 gridline for C4 and above 25 for SlimPajama, against 15.93 and 16.01 in Table 2, where both are lower than WikiText (16.29). The LLaMA3-8B GPTQ code bar for C4 is above the 0.4 gridline, in line with the prose value 44.29 and against 35.80 in Table 2.
8. **Figure 5 against Table 1.** Figure 5 plots CommonsenseQA calibration in three formats. Its perplexity panel has 17.5 as the highest labelled tick and all four curves lie inside the frame, and its commonsense panel has 70 as the highest labelled tick. Table 1's CommonsenseQA rows print perplexities of 18.54, 19.36 and 18.53 for three of those four configurations and commonsense scores of 71.25 and 72.86 for the two Qwen2.5-7B ones. Figure 5 also shows CommonsenseQA calibration lowering perplexity as the format gets richer, while Table 1 and the text of p.6 say subject data raises perplexity.
9. **Smaller slips.** SlimPajama is recommended for math on p.7 and for commonsense on p.8. The text says AWQ is consistent across sample counts and reports a 7.69-point change in the same paragraph (p.4). Page 18 points to Appendix A for compression hyperparameters that are not there. The caption of Table 15 duplicates that of Table 12. Checklist item 7 answers yes to reporting error bars and points to Appendix C (p.38), where there are none; item 13 says no new assets are released (p.41) although code is; item 5 calls the named repository anonymous (p.38); item 10 says the work has no societal impact (p.39) while the ethics statement discusses impacts (p.31).

### Mine: other concerns

- **No variance, and wins everywhere.** Five seeds and t-tests are claimed (p.18) but no spread or test result is printed. COLA wins 232 of 232 cells, with margins over the best alternative as small as 0.05 perplexity and 0.17 accuracy points, and with a row ranking that barely varies across 30 model-compressor blocks.
- **Selection on the evaluation benchmarks.** Appendix J implies that the original COLA scored candidate datasets by full evaluations, and the proxy variant uses BoolQ, GSM8K and HumanEval, which are three of the reported benchmarks (p.26). Table 15's proportions were validated by an ablation on the reported capabilities (p.28). The baselines received no such tuning, so the comparison is optimistic by an unknown amount.
- **Unmatched baselines.** COLA draws on three sources and on reformatted text; every random baseline draws on one raw source. A random sample from COLA's own mixture and a random sample of the reformatted pool are both missing, so the tables cannot attribute the gain to activation-space selection.
- **Underspecified quantization.** Tensors quantized, granularity, grid type and all hyperparameters are missing (see Experimental setup). Nothing here can be compared with W4A16 g128 numbers in other notes.
- **Evaluation protocol.** The evaluation is not perplexity-only, which is a strength, but generation is sampled at temperature 0.7 and top-p 0.7 (p.18), which adds run-to-run noise to math and code scores on top of calibration noise. Capability scores are unweighted averages over benchmarks of very different sizes and no per-benchmark score is printed. Perplexity is an average over WikiText2 and PTB for instruction-tuned models, and WikiText is also a calibration source.
- **Stage 2 is not reproducible from the paper.** Rewriting passages into question-answer pairs with explicit intermediate steps (p.8) needs a writer. None is named, and Appendix T states that no LLM was used in the methodology (p.31). The calibration samples shown as COLA output (Figures 10-15, pp.32-35) include a four-language question-answer block and task-plus-reasoning layouts that do not look like raw WikiText, C4 or SlimPajama text. Two contain errors (mine, checked by script): the linear-programming example of Figure 15 names (30, 40) as the optimum, which violates its own material constraint (30 + 3·40 = 150 > 120); the feasible vertex is (36, 28) with profit 3,280, not 3,400. The code example of Figure 14 prints an output comment with eight substrings where the function returns ten, and gives a space bound that ignores the returned list. Nothing in the pipeline checks correctness, and whether correctness matters for calibration is untested.
- **The mechanism is not tested.** Representativeness and diversity are never measured, for COLA sets or for any other set. The only mechanistic evidence is Appendix E, whose transform is undefined and whose figures raise the problems listed under Results.
- **Claims the tables do not support.** Pruning benefiting most (Table 2 and Tables 5-8); RIA being more sensitive than SparseGPT (Table 10 against Table 2); source effects exceeding method differences (Table 2 shows source spreads of at most 1.62 points); perplexity not predicting capability, as argued from the 70B and 14B models (Table 9).
- **Overhead.** The pool size and the cost of forward passes are not reported, and the proxy and full-evaluation variants of Stage 1 need compress-and-evaluate loops that Table 14 does not count.
- **Scope for a PTQ reader.** One bit width, apparently weight-only, no activation or KV-cache quantization, no 2- or 3-bit regime, where other notes in this project find calibration effects to be larger.

## Relation to other work in this project

- **`SelfCalibration.md`** (Williams, Chrysostomou, Aletras) is the closest design: the same four compressors, 4-bit weights and five calibration sets per source with standard deviations. There AWQ at W4 barely depends on the text (four text sources within 0.04 on the five-model mean), GPTQ's spread across text sources is at most 1.4 points on any model, and no 4-bit result exceeds the uncompressed model by more than 0.2. Here subject-matched calibration moves the matching capability by 3.5 to 8.8 points at the same precision (Table 1), and results sit up to 21 points above the uncompressed model. On Llama 3.1 8B that note records SparseGPT at 2:4 sparsity losing 13.0 points of ten-task accuracy with C4; here unstructured 50% SparseGPT on LLaMA3-8B-Instruct loses 23.8 commonsense points (Tables 1 and 17). Models and task sets differ, so this is a tension and not a contradiction. The Self-Gen baseline here is the method of Ji et al.; the self-calibration recipe of that note is neither cited nor compared.
- **`CalibrationOutliers.md`** (Paglieri et al.) finds, for Llama-3 8B among others under GPTQ and AWQ at W4A16, that content-specific calibration gives no significant gain and that non-English calibration does not hurt modern models. This paper claims both effects on LLaMA3-8B, with large magnitudes. The evaluations differ (that study has no math or code benchmark), but the perplexity and commonsense panels of Figure 6 here also move with language (as rendered), which that study did not see.
- **`FragCal.md`** uses paired seeds and confidence intervals on a panel that includes Qwen2.5-7B-Instruct. At W4 task-informed calibration moves every method's mean by at most 0.08 points; for single-pass GPTQ and AWQ at W3 the changes are +0.23 [-0.91, +1.37] and -0.04 [-0.36, +0.28]; effects appear at W2 and for iterative optimizers. The W4 single-pass effects reported here are one to two orders of magnitude larger. That note also records that calibration items with wrong answers keep about 90% of the gain, which bears on the claim that explicit reasoning chains are what helps (Figure 5) and on the incorrect chain in Figure 15.
- **`ZipCal.md`** uses COLA as its model-dependent baseline. There COLA and a model-free lexical-coverage selector are within the printed standard deviations under GPTQ and AWQ at W4A16, COLA's token rank-frequency profile is described as close to random sampling, and COLA's selection takes 36 s to 5400 s per calibration category on an 8B model. That note lists data-integrity problems in ZipCal's own tables, so it is weak corroboration either way.
- **`AWQ.md`** (its Fig. 8) reports a cross-domain calibration penalty of about half a perplexity point for AWQ and 2.3 to 4.9 for GPTQ at 3 bits, and that AWQ needs fewer calibration sequences. The qualitative ordering here, AWQ least sensitive, agrees. The magnitudes claimed here for 4 bits are much larger than anything in that paper.
- **`GPTQ.md`** fixes the convention this paper inherits, 128 segments of 2048 tokens from C4, and notes that C4 perplexity is then not zero-shot. The same holds here for WikiText.
- **`MoEQuant.md`, `ReasoningPTQ.md`, `FAQ.md`** change the calibration data by generating it: self-sampling balanced over experts, the model's own reasoning traces on domain prompts, and chain-of-thought answers from a larger sibling model. COLA instead selects from existing corpora using full-precision activations, after an unspecified rewriting step. `ReasoningPTQ.md` locates the need for reasoning-style calibration at ternary precision and treats robustness to calibration data as roughly valid at 8 and 4 bits, which again is at odds with the 4-bit effects claimed here.

What this paper adds: the widest single-factor sweep in the project (length, amount, source, format, language, subject, difficulty) scored on math and code generation and not only on perplexity and multiple-choice tasks, and a concrete activation-space selection recipe. What it contradicts: the size of calibration effects at 4 bits found by the multi-draw studies in this project (`SelfCalibration.md`, `FragCal.md`, `CalibrationOutliers.md`). Given the inconsistencies listed above, its numbers should not be used as evidence in either direction until reproduced.

## Open questions and research hooks

1. **Mixture-matched control.** Draw 128 random sequences from the same source mixture as Table 15 and compare with COLA over at least five selection seeds with standard deviations. This isolates Stage 3. Prediction if clustering matters: COLA beats the mixture-matched random set by more than the seed spread.
2. **Does the selected set match the pool where the compressor looks?** For each layer compute $\|\mathbf H_l^{\text{sel}}-\mathbf H_l^{\text{pool}}\|_F/\|\mathbf H_l^{\text{pool}}\|_F$ (after normalising by token count) for COLA sets and for random sets of the same size. The one-per-cluster rule predicts a larger mismatch for COLA. Then test whether that mismatch, or the GPTQ loss on held-out data, predicts task accuracy.
3. **Select in the space the objective uses.** Replace mean-pooled hidden states by per-sample sketches of $\mathbf H_l$ and choose samples by moment matching (kernel herding) or by leverage in the top eigenspace of the pool Hessian. Compare with COLA and random at equal token budgets.
4. **Cluster-size weighting.** Sample from each cluster in proportion to its size, or weight each selected sample's contribution to $\mathbf H_l$ by cluster size, and see whether accuracy and Hessian mismatch change.
5. **Bit-width dependence.** Repeat the subject and COLA experiments at W3 and W2 with GPTQ, AWQ and an iterative method. `FragCal.md` predicts near-zero effects at W4 and growing effects below; this paper predicts multi-point effects already at W4.
6. **Can calibration lift a model above full precision?** Reproduce Qwen2.5-7B with 4-bit AWQ on HumanEval and MBPP against the uncompressed model with greedy decoding and a fixed chat template. If the 11-point excess disappears, the Table 17 comparison is an evaluation artefact.
7. **Is reasoning format or reasoning correctness the active ingredient?** Calibrate on the same question-answer items with correct chains, shuffled chains and deliberately wrong chains, at matched token counts. `FragCal.md`'s wrong-answer control suggests format exposure dominates.
8. **Spectral claim.** Compute band energy shares of $\mathbf W$ and of 4-bit GPTQ weights with a stated transform (row-wise DFT, column-wise DFT, and after a random permutation). The bound in the Mathematics section predicts changes far below those in Figure 9, and permutation invariance predicts no band structure. A better-posed alternative is the spectrum of $\Delta\mathbf W$ in the eigenbasis of $\mathbf H_l$.
9. **Stability of the selection.** Vary the projection seed, $d$, $k$, the aggregation rule and the layers used, and report the overlap of the selected sets and the spread of downstream accuracy. With 18% distance noise at $d=64$ the overlap may be low.
10. **Activation and KV-cache quantization.** Static activation ranges depend on extremes, which a cover of activation space targets more directly than a random sample. Test COLA-style selection for static W4A4 or KV4 clipping ranges, where the paper has no data.
11. **Leak-free Stage 1.** Score candidate datasets with held-out proxies only, nest the selection inside the evaluation, and report how much of the gain survives.

## Reproducibility

- **Code**: https://github.com/BokwaiHo/COLA.git (p.18, p.38). Not opened; nothing in this note comes from it. The repository is described as covering the COLA framework; whether it contains the compression and evaluation pipeline is not stated.
- **Given in the PDF**: checkpoints and dataset identifiers (pp.17-18, 24); default calibration size 128 × 2048 (p.3); $k=128$, $d=64$, $\alpha=0.6$ (p.24); minimum sample length 256 tokens (p.30); difficulty tiers (p.18); n-shot settings and decoding parameters (p.18); vLLM 0.7.2, lm-evaluation-harness v0.4.7, Python 3.11.11, Ubuntu 22.04 (p.18); hardware (p.18); curation time and memory (Table 14, p.28).
- **Seeds**: five runs with different seeds per experiment (p.18). Seed values, what the seed controls (sampling, projection matrix, k-means initialisation, decoding) and the spread across seeds are not given.
- **Missing**: every compression hyperparameter and the tensors quantized; implementation sources for the nine compressors; the candidate-pool size and composition; the hidden-state aggregation rule; the sentence-embedding model, tokenizer and reference corpus $D_c$ of Eq. 5; the capability weights $w_c$; the rewriting tool of Stage 2; the Self-Gen settings; the fine-tuning recipe of Appendix K; the transform of Appendix E; per-benchmark scores; uncompressed scores for the larger models; compression and evaluation runtimes.
- **Runtime**: only curation is timed (6.35 min and 5.54 min overall, Table 14). Checklist item 8 points to Appendix C for compute resources (p.39), which lists the hardware and no per-experiment time.
- **Bottom line**: the three-stage recipe can be re-implemented from pp.7-8 and p.24 once the unstated choices are filled in, but the reported numbers cannot be reproduced from the PDF, and several of them are mutually inconsistent as printed.
