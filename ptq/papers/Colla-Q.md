# Colla-Q: Toward Collaborative Experts in MoE Quantization via Minimax Precision Balancing

- **PDF**: `ptq/inbox/pdf/Colla-Q.pdf`. The title on p.1 is the one above. It matches the filename and the paper named in the task (arXiv 2609.18131).
- **Authors (p.1)**: Eunju Shin, Jongbin Ryu* (* corresponding author, p.1 footnote)
- **Affiliations (p.1)**: Ajou University, South Korea (both authors)
- **Venue / status**: no venue is printed anywhere in the PDF. As far as the PDF shows, this is an arXiv preprint. The layout (an unnumbered Limitations section after the conclusion on p.9, author-year citations) resembles the ACL template; that is my inference.
- **arXiv stamp (p.1 margin)**: arXiv:2609.18131v1 [cs.LG], 16 Sep 2026
- **Code (p.1, end of abstract)**: https://github.com/mmai-laboratory/Colla_Q (not opened; this note uses the PDF only)

## Read coverage

- 17 pages: main text pp.1-9 (Sections 1-5, Limitations, Acknowledgements), references pp.10-11, Appendix A.1-A.7 pp.12-17.
- Pages 1-9 and 12-17 read in full. Pages 10-11 (references) skimmed, used only to identify cited works.
- Every page was read in both forms: the page-marked text extraction and the rendered PDF chunks. Equations 1-12, Algorithm 1 and Tables 1-22 were checked on the rendered pages. Extraction and rendering agree on every number quoted here.
- Not recoverable, because the values are not printed: bar heights and the Size (GB) line in Fig. 1a; bar heights in Fig. 1b (its y-axis has no scale); bar heights in Fig. 3 (the same quantities are tabulated in Table 18, which I use); accuracy bars and the TFLOPS line in Fig. 4; density curves in Fig. 5; heatmap shades in Fig. 6.
- Fig. 7 prints a number in every cell. I read them from the rendered page. Their row means reproduce all 16 entries of Table 4 to within 0.1, so I quote them.
- I recomputed the Avg. column of every per-task table from its row. All agree to rounding except one cell (Table 1, PMQ at 1.57 bits; see Limitations). One more sits exactly on the rounding limit: Table 18's Avg. for Colla-Q with C4 calibration on Mixtral (printed 43.5, the three cells give 43.40).
- After writing, I machine-checked every table row in this note that carries four or more numbers against the text extraction. All match, apart from rows the check cannot cover: the Fig. 7 cell values (they exist only in the figure image) and Table 9 (kept on one line by the extraction; checked by eye).
- Tags: [my derivation], [my arithmetic], [my reading], [my estimate] mark my own work. [FROM MEMORY] marks anything that is not in the PDF. [Cross-check] marks statements taken from other local sources (the PMQ paper's text extraction `ptq/inbox/text/MC-MoE.txt`, other notes in `ptq/papers/`); these were added in the verification pass logged at the end.
- The PDF contains no text addressed to a reader or an agent.

## Core problem

Setting: weight-only, mixed-precision PTQ of Mixture-of-Experts LLMs at a model average of 1.57 to 2.54 bits (p.9). Each expert in an MoE block gets its own bit-width under a per-block bit budget, and GPTQ does the rounding (pp.5-6). The paper contributes only the rule that assigns bits to experts.

What the authors say fails without it:

1. MoE models keep every expert in memory although only a few are routed per token, so aggressive compression is wanted (p.1). The paper asserts that experts, being small, are especially sensitive to low-bit quantization and that the damage is uneven across experts (p.1). The only citation for that sensitivity claim is Dong et al. 2019, which the reference list (p.10) identifies as HAWQ, a Hessian-based mixed-precision paper (ICCV 2019) whose title does not mention MoE [FROM MEMORY: its experiments are on convolutional networks].
2. Existing MoE allocators (PMQ, QuantMoE-Bench, MxMoE) are described as giving more bits to frequently routed experts (p.2). Two objections: (a) nothing protects an expert that is already weak, and under an ensemble view one badly degraded expert pulls down the aggregated block output (pp.1-2, Fig. 2); (b) routing statistics move with the calibration domain, so the allocation depends on the calibration set (p.2, Table 4, Fig. 3).

Claimed fix, Colla-Q (p.3), in two parts:

- A label-free per-expert score ρ, called activation entropy: the ratio of within-channel variance to total variance of the expert's FFN output activations. Lower ρ is read as a better expert (Sec. 3.2, p.4).
- Minimax precision balancing: start every expert at 1 bit, then repeatedly give one more bit to the expert with the largest ρ times its GPTQ output error at the current bit-width, until the block budget is spent (Sec. 3.3, Algorithm 1, p.5).

Claimed outcome (abstract, p.1): improved overall MoE performance and less dependence on the calibration set. The abstract names no baseline; the comparison with routing-based allocation is made in the body (pp.2, 6-7).

In plain terms it is a greedy bottleneck allocation. Each extra bit goes to whichever expert currently looks worst, where worst means weak in full precision (high ρ) times hurt by quantization (large output error). The authors say they prefer balance "even if it does not maximize the average performance" (Shin and Ryu, p.5).

## Mathematics

The paper has no theorem and no proof. Equations 1-10 are in the main text, 11-12 in the appendix.

### MoE block as an ensemble (Sec. 3.1, pp.3-4)

Block output for input $\mathbf x$, with $\hat E$ the set of routed experts ($k$ of them), $e(\mathbf x)$ an expert's output and $g_e(\mathbf x)$ its routing weight (Eq. 1, p.3):

$$\hat{\mathbf y}=\sum_{e\in\hat E}g_e(\mathbf x)\cdot e(\mathbf x)$$

With $R_e$ described as the expected error of expert $e$, and assuming the errors of different experts are uncorrelated (Eq. 2, p.3):

$$\mathcal E_{ens}\approx\sum_{e\in\hat E}\big(\bar g_e(\mathbf x)\big)^2R_e$$

Two more assumptions (p.3): the total expert error is fixed, $\sum_{e\in\hat E}R_e=\mathcal A$; and routing weights are roughly uniform in expectation over tokens, $\bar g_e\triangleq\mathbb E_{\mathbf x}[g_e(\mathbf x)]\approx 1/|\hat E|$, attributed to the load-balancing objective and checked in App. A.1. The paper then poses (Eq. 3, p.3)

$$\min_{\{R_e\}}\ \sum_{e\in\hat E}R_e^2\quad\text{s.t.}\quad\sum_{e\in\hat E}R_e=\mathcal A$$

and, citing strict convexity, gives the minimiser (Eq. 4, p.4)

$$R_{e_i}\approx R_{e_j}\approx\frac{\mathcal A}{|\hat E|}\qquad\forall\,e_i,e_j\in\hat E .$$

Conclusion drawn (p.4): unequal expert errors raise the lower bound of the ensemble error, so expert performance should be kept similar.

**[my derivation] What Eq. 2 needs.** Write $\boldsymbol\delta_e=\tilde e(\mathbf x)-e(\mathbf x)$ for the error of the quantized expert and assume quantization leaves routing unchanged. Then

$$\mathbb E\big\|\tilde{\mathbf y}-\hat{\mathbf y}\big\|^2=\sum_{e}\mathbb E\big[g_e^2\|\boldsymbol\delta_e\|^2\big]+\sum_{e\neq e'}\mathbb E\big[g_eg_{e'}\,\boldsymbol\delta_e^\top\boldsymbol\delta_{e'}\big].$$

The cross terms vanish if the errors are uncorrelated and zero-mean (the stated assumption covers the first, not the second). If $g_e$ is also independent of $\|\boldsymbol\delta_e\|^2$, the first term is $\sum_e\mathbb E[g_e^2]\,R_e$ with $R_e=\mathbb E\|\boldsymbol\delta_e\|^2$. Eq. 2 then replaces $\mathbb E[g_e^2]$ by $\bar g_e^2$, which needs the gate to vary little across tokens, since $\mathbb E[g_e^2]=\bar g_e^2+\mathrm{Var}(g_e)$. So three things are assumed without being stated: routing is unaffected by quantization (the routers are themselves quantized to 4 bits, p.14, and see inputs from quantized earlier blocks), gates are independent of the error, and gates barely vary per token. The printed $\bar g_e(\mathbf x)$ carries an argument although $\bar g_e$ is defined as an expectation over $\mathbf x$.

**[my derivation] Routing frequency drops out only by assumption.** Eq. 2 is a per-token statement. Over a token population each expert enters with its selection probability $\pi_e=\Pr[e\in\hat E(\mathbf x)]$:

$$\mathcal E_{ens}=\sum_{e\in E}\pi_e\;\mathbb E\big[g_e^2\|\boldsymbol\delta_e\|^2\,\big|\,e\in\hat E(\mathbf x)\big].$$

Under the paper's own uncorrelated-error model the expected block error therefore weights each expert's error by how often it is routed. That is the routing-frequency weighting the paper argues against. It disappears only if $\pi_e$ is uniform. App. A.1 tests the conditional mean gate (Eq. 11), not $\pi_e$.

**[my derivation] Eq. 3 does not follow from Eq. 2 as printed.** With $\bar g_e=1/k$, $k=|\hat E|$, Eq. 2 gives $\mathcal E_{ens}\approx k^{-2}\sum_eR_e=\mathcal A/k^2$, a constant on the constraint set, so there is nothing to minimise. Eq. 3 squares $R_e$ without comment. It would follow if $R_e$ were an error magnitude $r_e$ (an RMS error) with $\mathcal E_{ens}\approx\sum_e\bar g_e^2r_e^2$ and if the conserved quantity were $\sum_er_e$. The paper says neither, and gives no reason why any sum of errors should stay fixed when bits move between experts.

**[my derivation] Solving Eq. 3.** Lagrangian $\sum_eR_e^2-\lambda(\sum_eR_e-\mathcal A)$; stationarity gives $2R_e=\lambda$ for every $e$, hence $R_e=\mathcal A/k$. Equivalently

$$\sum_eR_e^2=\frac{\mathcal A^2}{k}+\sum_e\Big(R_e-\frac{\mathcal A}{k}\Big)^2,$$

so the excess over the minimum $\mathcal A^2/k$ is exactly the sum of squared deviations from the mean error. Eq. 4 is printed with approximately-equal signs although the minimiser is exact.

### Activation entropy ρ (Sec. 3.2, p.4)

Differential entropy of a Gaussian (Eq. 5, p.4):

$$H(x)=\tfrac12\ln(2\pi e\sigma^2)$$

valid when $p(x)\sim\mathcal N(\mu,\sigma^2)$. The Gaussian approximation for expert activations is checked in App. A.2.

Proxy for expert performance, lower is better (Eq. 6, p.4):

$$\rho=\frac{\exp(2H_{within})}{\exp(2H_{total})}\propto\frac{\sigma^2_{within}}{\sigma^2_{total}}$$

Variances (Eq. 7, p.4), with $\mathcal T_e$ the tokens routed to expert $e$, $\mathcal C$ the output channels and $A_{t,c}$ the expert FFN output at token $t$, channel $c$:

$$\sigma^2_{within}=\frac{1}{|\mathcal T_e||\mathcal C|}\sum_{t\in\mathcal T_e}\sum_{c\in\mathcal C}\big(A_{t,c}-\mu_c\big)^2,\qquad
\sigma^2_{total}=\frac{1}{|\mathcal T_e||\mathcal C|}\sum_{t\in\mathcal T_e}\sum_{c\in\mathcal C}\big(A_{t,c}-\bar\mu\big)^2$$

$$\mu_c=\frac{1}{|\mathcal T_e|}\sum_{t\in\mathcal T_e}A_{t,c},\qquad\bar\mu=\frac{1}{|\mathcal T_e||\mathcal C|}\sum_{t\in\mathcal T_e}\sum_{c\in\mathcal C}A_{t,c}$$

The paper's reading (p.4): the denominator stands for the expert's capacity to represent diverse features over its routed tokens; the numerator stands for uncertainty; each channel is hypothesised to encode a specific input pattern, so high within-channel variance means a less predictable expert. A random-forest analogy (Breiman 2001, strength and correlation) is offered as support. No derivation links ρ to task performance. The empirical check is App. A.3.

[FROM MEMORY] Breiman's bound is $PE^*\le\bar\rho\,(1-s^2)/s^2$, with $s$ the strength (expected margin of the trees) and $\bar\rho$ the mean correlation between trees. Strength measures accuracy and correlation measures dependence between ensemble members. Neither is an uncertainty or a representation capacity, so the analogy on p.4 is one of form (a ratio) only.

**[my derivation] ρ is exactly a variance ratio.** From Eq. 5, $\exp(2H)=2\pi e\,\sigma^2$. If $H_{within}$ and $H_{total}$ are entropies of Gaussians with the variances of Eq. 7, then $\rho=\sigma^2_{within}/\sigma^2_{total}$ with equality, not just proportionality. The paper never defines $H_{within}$ on its own. If it were the mean of per-channel entropies, then $\exp(2\bar H)=2\pi e\,(\prod_c\sigma_c^2)^{1/|\mathcal C|}$, a geometric mean of channel variances, which is not proportional to the pooled $\sigma^2_{within}$ of Eq. 7 (the arithmetic mean of the $\sigma_c^2$). Eq. 7 is what gets computed, so ρ needs neither a Gaussian assumption nor an entropy; those supply only the name. Both entropies are entropies of pooled scalar values, not the joint entropy $\tfrac12\ln\det(2\pi e\Sigma)$ of the $|\mathcal C|$-dimensional output.

**[my derivation] ρ is one minus an ANOVA ratio.** Since $\sum_t(A_{t,c}-\mu_c)=0$ for every channel,

$$\sigma^2_{total}=\sigma^2_{within}+\sigma^2_{between},\qquad\sigma^2_{between}=\frac{1}{|\mathcal C|}\sum_{c\in\mathcal C}(\mu_c-\bar\mu)^2,\qquad\rho=1-\frac{\sigma^2_{between}}{\sigma^2_{total}}\in[0,1].$$

Consequences:

- ρ is the share of the expert's output variance that changes from token to token. $1-\rho$ is the share carried by a fixed per-channel offset pattern (the spread of the channel means).
- Low ρ, read as a good expert, therefore means an output dominated by a token-independent vector. An expert that emits the same vector for every token has ρ = 0 and ranks best. An expert whose channel means are all equal has ρ = 1 and ranks worst.
- ρ is invariant to rescaling the expert output, so it says nothing about how much the expert contributes to the residual stream.
- ρ is computed on full-precision activations (p.5, p.8). It contains no information about quantization.
- The prose describes the numerator as uncertainty across channels (p.4). In Eq. 7 the within term is variance across tokens inside each channel; the across-channel spread of means is what the denominator adds.

### Allocation objective (Sec. 3.3, pp.4-5)

Sum objective attributed to earlier MoE methods, citing PMQ (Eq. 8, p.4), for the $N$ experts of one MoE block:

$$\min_{\mathbf b}\ \sum_{i=1}^{N}\mathcal L(b_{e_i})\quad\text{s.t.}\quad\sum_{i=1}^{N}b_{e_i}\le B_{total},\qquad1\le b_{e_i}\le B_{max}$$

$b_e$ is the bit-width of expert $e$ and $B_{total}$ the bit total assigned to the block (p.5).

Colla-Q's objective (Eq. 9, p.5), printed without restating the constraints:

$$\mathbf b^*=\arg\min_{\mathbf b}\Big(\max_{i=1}^{N}\mathcal L(b_{e_i})\Big)$$

Per-expert loss (Eq. 10, p.5), with $e_i(\mathbf x)$ the full-precision expert output and $\tilde e_i(\mathbf x;b)$ the output after GPTQ at $b$ bits:

$$\mathcal L(b_{e_i})=\rho_{e_i}\times\underbrace{\big\|e_i(\mathbf x)-\tilde e_i(\mathbf x;b_{e_i})\big\|_2^2}_{\text{quantization error}}$$

Not specified: which tokens $\mathbf x$ ranges over (those routed to $e_i$, or all), whether the squared norm is summed or averaged over tokens, whether inputs come from the full-precision model or from the already-quantized prefix, and which calibration set drives the GPTQ run inside the loss. The product form is asserted, not derived.

**[my derivation] Eq. 10 does not implement Eq. 4.** Section 3.1 argues for equal errors $R_e$. Minimising $\max_e\rho_e\cdot\mathrm{err}_e$ pushes toward equal products, that is $\mathrm{err}_e\propto1/\rho_e$: unequal quantization errors by design, smaller for experts with high ρ. That fits the protect-the-weak story but not the equal-error condition offered as its motivation.

**[my derivation] Under the textbook error model the sum and minimax objectives coincide.** Take $\mathcal L_e(b)=c_e4^{-b}$ (high-resolution model; the paper does not use it).

- Continuous bits with $\sum_eb_e=B$: stationarity of the sum objective is $-2\ln2\,c_e4^{-b_e}+\lambda=0$, so all $c_e4^{-b_e}$ are equal at the optimum. The minimax optimum also has all losses equal. Both give $b_e^*=B/N+\tfrac12\log_2(c_e/G)$ with $G=(\prod_ec_e)^{1/N}$. Equal loss per expert is already the optimality condition of the sum objective (reverse water-filling; compare the equal-loss principle in `BAQ.md`).
- Integer bits: the gain from one more bit is $\mathcal L_e(b)-\mathcal L_e(b+1)=\tfrac34\mathcal L_e(b)$, so the expert with the largest marginal gain is the expert with the largest current loss at every step. Greedy marginal analysis is exact for a separable sum with decreasing marginal gains, so in this model Algorithm 1 solves Eq. 8 and Eq. 9 at once.
- Any real difference between a sum-objective allocator and Colla-Q on the same loss table must therefore come from errors that do not fall by a constant factor per bit (plausible at 1 to 3 bits), from the box constraints, or from a different loss definition. In this model ρ moves an expert's allocation by $\tfrac12\log_2$ of its ratio to the block's geometric-mean ρ: a factor of 4 in ρ is worth one bit. The paper never prints ρ values or their spread, so how often ρ can change an integer allocation is unknown.

**[my derivation] Algorithm 1 solves Eq. 9 exactly when each $\mathcal L_e(b)$ is non-increasing in $b$.** Let $\tau^*$ be the optimal value and $\mathbf b^\circ$ an optimal allocation. Experts at the cap satisfy $\mathcal L_e(b_{max})\le\mathcal L_e(b^\circ_e)\le\tau^*$. While the current maximum exceeds $\tau^*$, the argmax is an uncapped expert $k$ with $\mathcal L_k(b_k)>\tau^*\ge\mathcal L_k(b^\circ_k)$, hence $b_k<b^\circ_k$. By induction $b_e\le b^\circ_e$ for all $e$ during this phase, so $\sum_eb_e\le\sum_eb^\circ_e\le B_{total}$, with equality only if $\mathbf b=\mathbf b^\circ$, which contradicts the maximum exceeding $\tau^*$. The budget cannot run out before the maximum has fallen to $\tau^*$, and later increments never raise a loss. This matters for reading Table 20 (see Ablations).

### Appendix equations

Conditional mean gate of an expert, over the tokens that select it (Eq. 11, p.12):

$$\bar g_e=\frac{\sum_xg_e(x)\,\mathbf 1[e\in\hat E(x)]}{\sum_x\mathbf 1[e\in\hat E(x)]}$$

The check statistic is the mean absolute difference (MAD) between $\bar g_e$ and $1/|\hat E(x)|$ across experts, per layer (p.12).

**[my derivation]** If the $k$ selected gates are renormalised to sum to one per token (the case for Mixtral's top-2 routing [FROM MEMORY]), then with $T$ tokens and $n_e$ selections of expert $e$, $\sum_en_e\bar g_e=T$ and $\sum_en_e=kT$. The $n_e$-weighted mean of $\bar g_e$ is $1/k$ identically. An expert-wise average near $1/k$ is forced by normalisation; only the spread (the MAD) is informative. The statistic also averages over tokens first, so it says nothing about per-token gates, which Eq. 2 needs.

Block-averaged cosine similarity between the metric vectors obtained from two calibration sets (Eq. 12, p.14), with $\mathcal L$ the set of MoE blocks and $\mathbf a_l$, $\mathbf b_l$ the per-expert metric vectors of block $l$:

$$S=\frac{1}{|\mathcal L|}\sum_{l\in\mathcal L}\frac{\mathbf a_l^\top\mathbf b_l}{\|\mathbf a_l\|_2\,\|\mathbf b_l\|_2}$$

## Algorithm

Algorithm 1 (p.5), restated step by step in my own notation:

```
input : experts e_1..e_N of one MoE block, budget B_total, cap b_max, weights rho_1..rho_N
state : b_i = 1 for every i                          # all experts start at 1 bit      (step 3)
while sum(b) < B_total:                              # step 4
    cand = [i for i in 1..N if b_i < b_max]          # step 5
    if cand is empty: break                          # steps 6-7, every expert at the cap
    for i in cand:                                   # steps 8-10
        err_i  = || e_i(x) - GPTQ(e_i, b_i)(x) ||_2^2    # output error at the current bit-width
        loss_i = rho_i * err_i
    j = argmax over cand of loss_i                   # step 11, the currently worst expert
    b_j = b_j + 1                                    # steps 12-13, one more bit
return b                                             # step 14
```

Surrounding pipeline, reconstructed from Sec. 4.1 (pp.5-6) and App. A.4 (p.14). The paper has no end-to-end pseudocode and does not state the order of steps:

```
per MoE block:
    attention and gating (router) modules: GPTQ at 4 bits
    collect full-precision expert outputs A[t, c] for the tokens routed to each expert    # 128 C4 sequences
    rho_e = var_within(A_e) / var_total(A_e)                                              # Eq. 6-7
    b     = Algorithm 1 (experts, B_total, b_max, rho)
    expert e: GPTQ at b_e bits                                                            # 128 WikiText2 sequences
DeepSeek only: first-layer dense MLP at 4-bit per-channel GPTQ;
               shared experts fixed at 2 bits (1.57 and 2.05 targets) or 4 bits (2.54 target)
```

Notes:

- The loop runs $B_{total}-N$ times unless every expert reaches the cap. The text calls the procedure recursive (p.5); it is a plain iteration.
- $b_{max}$ and $B_{total}$ are never given numerically. Evidence in the PDF: experts are executed with INT1, INT2 or INT3 kernels (p.14), and Fig. 1b prints per-expert bit labels 16/2/1, 16/2/3, 16/3/1, 16/2/3, 16/2/3, 16/1/2, 16/3/2, 16/1/1 for E1-E8 (p.1). Reading each triple in bar order as FP16 / Colla-Q / baseline [my reading], both allocations use only 1 to 3 bits and sum to 16 bits over 8 experts. So $b_{max}=3$ and an expert average of 2 bits in that block.
- [my arithmetic; Mixtral dimensions FROM MEMORY: hidden size 4096, FFN width 14336, three FFN matrices per expert, K/V projections 1024 wide] Experts hold about 45.10B of about 46.44B linear-layer parameters. Expert averages of 2.5, 2.0 and 1.5 bits with 4-bit attention and routers give model averages of 2.54, 2.06 and 1.57 bits. On Mixtral the three labels therefore correspond to 20, 16 and 12 bits per 8-expert block on average (2.05 looks like 2.058 truncated). [Cross-check] `MC-MoE.md` supports this reading: the labels 2.54 / 2.05 / 1.57 are PMQ's, PMQ's experts take 1, 2 or 3 bits with attention and gating at 4 bits, and its decoded allocation maps give exactly 20 / 16 / 12 bits in every Mixtral block. Colla-Q itself never states its per-block budget; it only reports its rows under the same Bits labels as PMQ (Table 1). The same three labels are used for DeepSeek and Phi3.5 (Table 2) without showing the computation.
- Whether $B_{total}$ is the same in every block is not stated. Bits are never traded between blocks.
- Symbols are reused: $\mathcal C$ is the channel set in Eq. 7 and the candidate set in Algorithm 1; $E$ is the expert set, $\mathcal E_c$ an error and $\mathcal E_{ens}$ the ensemble error; $B_{max}$ in Eq. 8 is $b_{max}$ in Algorithm 1.

Cost. The paper reports no complexity, memory, time or hardware for the allocation or for quantization. [my estimate] Steps 8-10 need the GPTQ output error of each candidate at its current bit-width. With caching that is one GPTQ run per (expert, visited bit-width): $N$ runs at 1 bit plus one per added bit, so $B_{total}$ expert quantizations per block against $N$ for a single uniform pass. On the Mixtral budgets above that is 1.5 to 2.5 times the expert GPTQ work, plus the forward passes that collect outputs. Read literally (recompute for all candidates in every iteration) it is up to $N(B_{total}-N)$ runs. ρ itself is cheap: per-channel sums and sums of squares can be accumulated online in $O(|\mathcal C|)$ memory per expert.

## Experimental setup

**Models (p.5; Table 14, p.14)**

| Model | Layers | #Experts | Top-k | Params (B) | Mem. (GB) |
|---|---|---|---|---|---|
| Mixtral 8×7B | 32 | 8 | 2 | 46.7 | 96.8 |
| DeepSeek-16B-Base | 28 | 64+2 | 6 | 16 | 30.4 |
| Phi3.5-MoE | 32 | 16 | 2 | 42 | 83.8 |

64+2 is read here as 64 routed plus 2 shared experts [my reading: the paper does not define it, but it speaks of shared experts on pp.13-14, lists 64 experts with top-6 routing in Table 11, and counts 1,782 = 27 × 66 experts in Table 12]. DeepSeek's first layer is a dense MLP, not an MoE block (p.14).

**Bit-widths.** Model averages of 2.54, 2.05 and 1.57 bits for the mixed-precision methods; uniform 2-bit GPTQ (Mixtral only); FP16 reference printed as 16 (Tables 1, 2). The Table 1 caption defines Bits as each method's average effective bit-width. App. A.4 (p.14) says these are model-level averages from discrete per-expert assignments with attention and gating fixed at 4 bits, not fractional-bit kernels.

**What is quantized**

- Weights only (p.9). Activations stay FP16 (the kernels are INT1, INT2, INT3 times FP16, p.14). The KV cache is not discussed.
- Expert FFN weights: mixed precision, one bit-width per expert, by GPTQ (p.5).
- Attention and gating (router) modules: 4-bit GPTQ, for PMQ, MxMoE and Colla-Q (pp.13-14).
- DeepSeek: dense first layer at 4-bit per-channel GPTQ; shared experts fixed at 2 bits for the 1.57 and 2.05 targets and 4 bits for the 2.54 target, for PMQ and Colla-Q (p.14).
- Embeddings, LM head, norms: not mentioned.
- Quantizer details (symmetric or asymmetric grid, grouping, clipping, damping, how a 1-bit GPTQ grid is defined): not stated. Per-channel is stated only for DeepSeek's dense layer (p.14); the sentence ends "as well", which may mean the 4-bit attention and gating modules are per-channel too.

**Granularity.** Per expert by default; per linear layer inside experts as an ablation (Table 8).

**Calibration**

- Bit allocation: 128 sequences randomly sampled from C4 (p.5); App. A.4 says PMQ and Colla-Q both use C4 with 128 sequences (p.14). Sequence length is not stated for this step. The App. A.1 and A.2 analyses use 128 C4 samples of length 2048 (p.12).
- GPTQ: 128 sequences from WikiText2, in all experiments (p.6). Length not stated.
- The two statements fit together: p.5 says the bit-width allocation is determined on the C4 sample and p.6 calls WikiText2 the GPTQ calibration dataset. So C4 feeds the allocation statistics (ρ, and for PMQ the routing statistics) and WikiText2 feeds the GPTQ Hessians. Which set the error term of Eq. 10 is evaluated on is not stated explicitly; p.5 suggests C4, since that term is part of the allocation.
- Generalisation study: the allocation is repeated with C4, MathQA (Math), the French subset of Lambada_mul_fr (French) and BoolQ (QA) (p.5). Splits and sample counts for the three task datasets are not stated.

**Evaluation.** EleutherAI LM Evaluation Harness; eight zero-shot benchmarks: PIQA, ARC-Easy, ARC-Challenge, BoolQ, HellaSwag, WinoGrande, MathQA, MMLU (p.5). MMLU 5-shot on Mixtral (Tables 3, 15). Lambada_mul_fr appears only in the calibration study (Table 18). There is no perplexity anywhere in the paper.

**Baselines and where their numbers come from (App. A.4, pp.13-14)**

- Uniform: 2 bits for every expert (footnote 1, p.6). Whether attention is at 4 bits in this row is not stated; the Bits column says 2.
- BSP and OA-GPTQ (QuantMoE-Bench, Li et al. 2024): allocation per MoE block and per linear layer within experts. BSP ranks blocks with a separately trained predictor built on activation cosine similarity; OA-GPTQ scores weight outliers. WikiText2, 128 sequences of length 2048. BSP gives 4 bits to the top 25% of MoE blocks and 2 bits to the rest; OA-GPTQ does the same over linear layers within experts; both land at roughly 2.54 bits. Provenance: the appendix says the authors reproduced results only for the model configurations that the original paper does not report (p.13). So some cells are copied and some reproduced, and the tables do not mark which.
- MxMoE (Duanmu et al. 2025): linear-layer importance from quantization sensitivity and expert activation patterns. Reproduced with WikiText2, 128 sequences of length 2048; all linear layers in the allocation, including DeepSeek's shared expert (not fixed); attention and gating at 4 bits; runtime-cost weight r = 1 (pp.13-14).
- PMQ (Huang et al. 2025): expert-level allocation with a routing-based metric (routing frequency and routing weight, p.7) solved by an ILP (p.16). C4, 128 sequences (p.14). The paper does not say whether the PMQ rows are copied or rerun; the ablations (Tables 5, 6, 18, 19) require a working PMQ implementation, and the A.4 wording ("we apply", p.14) reads like the authors' own runs.
  - [Cross-check against the PMQ paper, `ptq/inbox/text/MC-MoE.txt` and `MC-MoE.md`; not in this PDF] The Mixtral PMQ rows are the PMQ paper's published numbers. All 27 cells of the three PMQ rows in Table 1 equal that paper's Table 2 values rounded to one decimal (2.54 bits there: PIQA 80.52, ARC-e 77.10, ARC-c 51.28, BoolQ 82.54, HellaSwag 79.03, WinoGrande 73.95, MathQA 39.18, MMLU 56.37, average 67.50), and the three PMQ cells of Table 15 equal its 5-shot table (61.19, 49.84, 33.44). The same numbers fill the PMQ-metric / ILP cell of Table 19.
  - The FP16 and uniform 2-bit rows are not copies: they differ from the PMQ paper's rows by up to 2.5 and 1.3 points per task (see Results). The PMQ paper has no DeepSeek-16B or Phi3.5 table, so those PMQ rows must be this paper's reproduction.

**Hardware.** Only for the kernel benchmark: one NVIDIA RTX 3090 24GB (p.14). Nothing for quantization or evaluation.

## Results

All numbers are accuracy in percent. Avg. in Tables 1, 5, 6, 16, 17 and 19-22 is the mean over the eight tasks. Avg. in Tables 2, 7, 8 is the mean of MMLU and C.S Avg. (the mean of the seven non-MMLU tasks), so MMLU carries half the weight there. The two definitions give different FP16 references for the same model (Mixtral: 72.4 in Table 1, 70.4 in Tables 7 and 8).

### Mixtral 8×7B, zero-shot (Table 1, p.6)

| Bits | Method | MMLU | PIQA | ARC-e | ARC-c | BoolQ | HellaS. | Wino. | MathQA | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | - | 67.8 | 83.6 | 84.2 | 56.5 | 85.0 | 84.0 | 76.2 | 41.7 | 72.4 |
| 2 | Uniform | 30.2 | 60.7 | 47.1 | 25.7 | 62.3 | 41.9 | 52.8 | 22.4 | 42.9 |
| 2.54 | OA-GPTQ | 30.3 | 69.6 | 57.0 | 34.7 | 58.1 | 59.9 | 61.3 | 26.6 | 49.7 |
| 2.54 | BSP | 25.1 | 62.8 | 49.4 | 29.8 | 53.8 | 51.5 | 56.0 | 23.9 | 44.0 |
| 2.54 | MxMoE | 54.4 | 79.7 | 74.8 | 50.0 | 79.1 | 78.1 | 71.2 | 33.1 | 65.1 |
| 2.54 | PMQ | 56.4 | 80.5 | 77.1 | 51.3 | 82.5 | 79.0 | 74.0 | 39.2 | 67.5 |
| 2.54 | Colla-Q | 59.4 | 80.5 | 79.8 | 54.0 | 84.7 | 78.5 | 74.9 | 36.5 | 68.5 |
| 2.05 | MxMoE | 42.3 | 75.4 | 68.6 | 41.5 | 71.4 | 71.7 | 66.8 | 29.9 | 58.4 |
| 2.05 | PMQ | 46.8 | 79.2 | 73.1 | 48.4 | 80.6 | 75.0 | 71.3 | 31.8 | 63.3 |
| 2.05 | Colla-Q | 52.9 | 77.8 | 74.9 | 46.4 | 83.3 | 72.4 | 72.0 | 32.3 | 64.0 |
| 1.57 | MxMoE | 28.5 | 61.7 | 49.5 | 29.8 | 64.1 | 46.2 | 60.0 | 24.5 | 45.5 |
| 1.57 | PMQ | 32.3 | 72.4 | 62.5 | 37.9 | 73.6 | 63.2 | 66.4 | 26.8 | 54.5 |
| 1.57 | Colla-Q | 36.6 | 71.0 | 63.1 | 36.2 | 75.8 | 59.8 | 66.2 | 26.9 | 54.5 |

- Colla-Q minus PMQ on the eight-task average: +1.0, +0.7, 0.0 at 2.54, 2.05, 1.57 bits.
- [my arithmetic] Tasks won / tied / lost against PMQ: 5/1/2, 5/0/3, 4/0/4. MMLU is +3.0, +6.1, +4.3 and BoolQ +2.2, +2.7, +2.2, while HellaSwag is -0.5, -2.6, -3.4 and MathQA is -2.7 at 2.54 bits (36.5 against 39.2).
- [my arithmetic] On the seven non-MMLU tasks the means are Colla-Q 69.8 / 65.6 / 57.0 (also printed in Table 7) against PMQ 69.1 / 65.6 / 57.5. Colla-Q is ahead only at 2.54 bits, level at 2.05 and behind at 1.57. The 2.05-bit lead and the 1.57-bit tie come from MMLU alone.
- Uniform 2-bit (42.9) is 15.5 to 21.1 points below the three mixed-precision methods at 2.05 bits (58.4, 63.3, 64.0).
- OA-GPTQ and BSP are 15 to 25 points below MxMoE, PMQ and Colla-Q at the same nominal 2.54 bits.
- [Cross-check against the PMQ paper, `ptq/inbox/text/MC-MoE.txt`; not in this PDF] The three PMQ rows above are the PMQ paper's own printed numbers rounded to one decimal (see Experimental setup), so on Mixtral the table compares published PMQ numbers with this paper's runs. The two pipelines do not score the unquantized model alike. This paper's FP16 row minus the PMQ paper's 16-bit row is MMLU -0.1, PIQA -1.6, ARC-e +0.2, ARC-c -0.7, BoolQ -0.35, HellaSwag +2.5, WinoGrande +0.3, MathQA +2.4 (eight-cell means 72.38 against 72.04). The uniform 2-bit rows differ by up to 1.3 (PIQA 60.7 here, 61.98 there). Offsets of up to 2.5 points on the unquantized model are of the same order as the per-task Colla-Q minus PMQ gaps, 15 of 24 of which lie within ±2.5 [my arithmetic].
- [my arithmetic, same sources] Measured as the drop from each pipeline's own FP16 cell mean, Colla-Q loses 3.8 / 8.4 / 17.9 points (from cell means; 3.9 / 8.4 / 17.9 on the printed averages) and PMQ 4.5 / 8.8 / 17.7. On that footing Colla-Q is ahead by 0.7 and 0.4 at 2.54 and 2.05 bits and behind by about 0.25 at 1.57, instead of +1.0, +0.7, 0.0. The PMQ paper's 1.57-bit cells average 54.36 although it prints 54.49, which is where Table 1's 54.5 comes from.

### DeepSeek-16B-Base, zero-shot (Table 16, p.15; last two columns from Table 2, p.6)

| Bits | Method | MMLU | PIQA | ARC-e | ARC-c | BoolQ | HellaS. | Wino. | MathQA | Avg. | C.S Avg. (T2) | Avg. (T2) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | - | 38.0 | 80.0 | 76.0 | 47.7 | 72.3 | 77.4 | 71.0 | 31.5 | 61.7 | 65.1 | 51.6 |
| 2.54 | OA-GPTQ | 33.3 | 78.6 | 72.9 | 42.1 | 70.5 | 72.1 | 69.0 | 28.3 | 58.3 | 61.9 | 47.6 |
| 2.54 | BSP | 29.7 | 76.6 | 69.3 | 39.7 | 47.5 | 70.5 | 66.1 | 27.1 | 53.3 | 56.7 | 43.2 |
| 2.54 | MxMoE | 29.8 | 79.3 | 72.8 | 43.2 | 67.7 | 74.3 | 68.1 | 29.5 | 58.1 | 62.1 | 46.0 |
| 2.54 | PMQ | 32.8 | 78.9 | 70.1 | 41.8 | 74.2 | 71.0 | 67.9 | 29.3 | 58.2 | 61.9 | 47.3 |
| 2.54 | Colla-Q | 33.4 | 79.8 | 74.7 | 42.8 | 72.3 | 74.1 | 69.1 | 29.8 | 59.5 | 63.2 | 48.3 |
| 2.05 | MxMoE | 26.4 | 75.7 | 67.1 | 37.6 | 66.3 | 64.4 | 66.2 | 27.0 | 53.8 | 57.8 | 42.1 |
| 2.05 | PMQ | 27.0 | 77.3 | 64.4 | 38.6 | 67.5 | 68.0 | 65.1 | 25.3 | 54.1 | 58.0 | 42.5 |
| 2.05 | Colla-Q | 27.1 | 77.0 | 68.7 | 38.7 | 69.1 | 67.3 | 66.5 | 26.8 | 55.2 | 59.2 | 43.1 |
| 1.57 | MxMoE | 24.0 | 63.9 | 40.5 | 23.9 | 63.4 | 43.0 | 59.1 | 24.2 | 42.8 | 45.4 | 34.7 |
| 1.57 | PMQ | 22.6 | 73.0 | 62.0 | 34.6 | 63.0 | 58.3 | 63.4 | 23.5 | 50.1 | 54.0 | 38.3 |
| 1.57 | Colla-Q | 23.3 | 72.6 | 64.3 | 35.1 | 64.0 | 57.6 | 65.0 | 24.5 | 50.8 | 54.7 | 39.0 |

### Phi3.5-MoE, zero-shot (Table 17, p.15; last two columns from Table 2, p.6)

| Bits | Method | MMLU | PIQA | ARC-e | ARC-c | BoolQ | HellaS. | Wino. | MathQA | Avg. | C.S Avg. (T2) | Avg. (T2) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | - | 76.6 | 78.2 | 65.0 | 53.6 | 88.4 | 79.1 | 75.9 | 37.3 | 69.3 | 68.2 | 72.4 |
| 2.54 | OA-GPTQ | 43.8 | 66.0 | 55.7 | 40.1 | 69.9 | 60.9 | 58.3 | 22.6 | 52.2 | 53.4 | 48.6 |
| 2.54 | BSP | 39.4 | 60.0 | 42.4 | 33.8 | 56.5 | 48.3 | 51.5 | 22.0 | 44.2 | 44.9 | 42.2 |
| 2.54 | MxMoE | 43.9 | 64.1 | 51.6 | 38.9 | 64.7 | 57.8 | 58.5 | 23.3 | 50.3 | 51.3 | 47.6 |
| 2.54 | PMQ | 50.7 | 71.6 | 58.6 | 42.3 | 76.6 | 70.0 | 62.9 | 22.5 | 56.9 | 57.8 | 54.2 |
| 2.54 | Colla-Q | 51.8 | 72.1 | 59.2 | 41.6 | 76.3 | 70.7 | 63.6 | 25.5 | 57.6 | 58.4 | 55.1 |
| 2.05 | MxMoE | 27.8 | 57.9 | 41.3 | 26.5 | 53.7 | 44.6 | 51.5 | 20.7 | 40.5 | 42.3 | 35.1 |
| 2.05 | PMQ | 25.4 | 64.6 | 50.5 | 36.0 | 59.9 | 60.4 | 60.2 | 22.0 | 47.4 | 50.5 | 38.0 |
| 2.05 | Colla-Q | 28.3 | 68.1 | 51.0 | 37.4 | 67.6 | 61.4 | 60.9 | 23.8 | 49.8 | 52.9 | 40.6 |
| 1.57 | MxMoE | 23.7 | 53.1 | 32.3 | 27.1 | 55.4 | 32.4 | 50.0 | 21.1 | 36.8 | 38.8 | 31.3 |
| 1.57 | PMQ | 23.5 | 56.8 | 37.9 | 31.4 | 50.6 | 43.4 | 53.1 | 19.4 | 39.5 | 41.8 | 32.7 |
| 1.57 | Colla-Q | 24.3 | 59.8 | 40.8 | 29.6 | 54.6 | 42.7 | 54.9 | 20.7 | 40.9 | 43.3 | 33.8 |

Across the two models [my arithmetic from Tables 16-17]:

- Colla-Q minus PMQ, eight-task average: DeepSeek +1.3, +1.1, +0.7; Phi3.5 +0.7, +2.4, +1.4 (2.54, 2.05, 1.57 bits). Tasks won against PMQ: DeepSeek 7, 6, 6 of 8; Phi3.5 6, 8, 6 of 8.
- On Table 2's own Avg. (MMLU and C.S Avg. weighted equally) the same gaps are DeepSeek +1.0, +0.6, +0.7 and Phi3.5 +0.9, +2.6, +1.1.
- On DeepSeek at 2.54 bits OA-GPTQ (58.3), PMQ (58.2) and MxMoE (58.1) are level; Colla-Q is 1.2 above the best of them. OA-GPTQ's MMLU (33.3) is within 0.1 of Colla-Q's (33.4). PMQ's BoolQ (74.2) is above the FP16 score (72.3) and Colla-Q's equals it, a sign of how much single-task noise these cells carry.
- Drop from FP16 on the eight-task average for Colla-Q: Mixtral -3.9 / -8.4 / -17.9; DeepSeek -2.2 / -6.5 / -10.9; Phi3.5 -11.7 / -19.5 / -28.4 at 2.54 / 2.05 / 1.57 bits. Phi3.5-MoE is far more fragile than Mixtral at the same nominal budget.
- Near-chance cells [chance levels FROM MEMORY: MMLU, ARC and HellaSwag 25%; MathQA 20%; PIQA and WinoGrande 50%; BoolQ majority class about 62%]: MMLU is 22.6 to 28.3 for every method on DeepSeek and Phi3.5 at 2.05 and 1.57 bits; MathQA is 19.4 to 26.9 at 1.57 bits on all three models; Phi3.5 BoolQ at 1.57 bits is 50.6 to 55.4, below the majority-class rate. Method differences in those cells are comparisons of noise.

### MMLU 5-shot, Mixtral (Table 3, p.6, is the 2.54-bit block; full Table 15, p.14)

| Bits | Method | MMLU 5-shot |
|---|---|---|
| 16 | - | 70.6 |
| 2.54 | OA-GPTQ | 58.1 |
| 2.54 | BSP | 51.7 |
| 2.54 | MxMoE | 59.1 |
| 2.54 | PMQ | 61.2 |
| 2.54 | Colla-Q | 62.5 |
| 2.05 | MxMoE | 50.2 |
| 2.05 | PMQ | 49.8 |
| 2.05 | Colla-Q | 53.2 |
| 1.57 | MxMoE | 29.1 |
| 1.57 | PMQ | 33.4 |
| 1.57 | Colla-Q | 34.1 |

[my arithmetic from Tables 1 and 15]

- Zero-shot to 5-shot change: FP16 +2.8; at 2.54 bits MxMoE +4.7, PMQ +4.8, Colla-Q +3.1, but OA-GPTQ +27.8 (30.3 to 58.1) and BSP +26.6 (25.1 to 51.7). At 2.05 bits MxMoE +7.9, PMQ +3.0, Colla-Q +0.3; at 1.57 bits MxMoE +0.6, PMQ +1.1, Colla-Q -2.5.
- Colla-Q's MMLU lead over PMQ shrinks from +3.0 / +6.1 / +4.3 zero-shot to +1.3 / +3.4 / +0.7 with five shots.
- At 1.57 bits Colla-Q's 5-shot score (34.1) is below its zero-shot score (36.6).
- At 2.05 bits MxMoE (50.2) is above PMQ (49.8) with five shots but 4.5 below it zero-shot.
- [Cross-check, `ptq/inbox/text/MC-MoE.txt`; not in this PDF] The PMQ and FP16 cells equal the PMQ paper's 5-shot table (61.19, 49.84, 33.44; 70.60). That paper's own reproduction of BSP at 2.54 bits scores 31.57 on 5-shot MMLU against 51.7 here, and 49.07 on the eight-task average against 44.0 in Table 1. Whichever BSP cells are copied from Li et al. and whichever are reproduced, the numbers in circulation for this one configuration differ by 5 to 20 points.

### Preliminary figures (p.1, p.2)

- Fig. 1a: BoolQ, MMLU and average zero-shot accuracy of Mixtral at 16, 2.54 and 2.05 bits for FP16, a series labelled SOTA, Colla-Q and a baseline with randomly assigned expert bit-widths, plus model size in GB. No values are printed, and the caption does not say which method SOTA is.
- Fig. 1b: per-expert performance for eight experts E1-E8 (apparently one Mixtral block; the caption names neither the block nor the budget), measured by the paper's own metric (caption), with the bit labels listed under Algorithm. The y-axis has no scale. The caption also asserts that strong experts tend to degrade less at low bit-widths; no number elsewhere in the paper backs this.
- Fig. 2: conceptual drawing only.

### Assumption checks (App. A.1-A.3)

**Uniform routing weights (A.1, p.12).** Mixtral, 128 C4 samples of length 2048, top-2 routing, reference value 0.5.

Table 9, conditional mean gate per expert, averaged over layers 0-31:

| E0 | E1 | E2 | E3 | E4 | E5 | E6 | E7 |
|---|---|---|---|---|---|---|---|
| 0.50 | 0.51 | 0.50 | 0.49 | 0.50 | 0.50 | 0.51 | 0.49 |

Table 10, layer-wise MAD from 0.5:

| Layer | MAD | Layer | MAD | Layer | MAD | Layer | MAD |
|---|---|---|---|---|---|---|---|
| 0 | 0.06 | 8 | 0.01 | 16 | 0.03 | 24 | 0.02 |
| 1 | 0.07 | 9 | 0.02 | 17 | 0.03 | 25 | 0.04 |
| 2 | 0.02 | 10 | 0.03 | 18 | 0.02 | 26 | 0.04 |
| 3 | 0.01 | 11 | 0.03 | 19 | 0.02 | 27 | 0.04 |
| 4 | 0.01 | 12 | 0.04 | 20 | 0.02 | 28 | 0.06 |
| 5 | 0.01 | 13 | 0.01 | 21 | 0.01 | 29 | 0.04 |
| 6 | 0.02 | 14 | 0.02 | 22 | 0.02 | 30 | 0.06 |
| 7 | 0.01 | 15 | 0.01 | 23 | 0.02 | 31 | 0.08 |

[my arithmetic] The mean over the 32 layers is 0.029. The largest values are at the two ends (layers 0, 1: 0.06, 0.07; layers 28, 30, 31: 0.06, 0.06, 0.08).

Table 11, other architectures:

| Model | #Experts / Top-k | Reference | Expert-wise avg. | Layer-wise MAD avg. |
|---|---|---|---|---|
| DeepSeek-MoE 16B-Base | 64 / 6 | 1/6 ≈ 0.167 | 0.165 | 0.024 |
| Phi3.5-MoE | 16 / 2 | 1/2 = 0.500 | 0.496 | 0.030 |

**Gaussianity of expert outputs (A.2, pp.12-13).** 128 C4 samples of length 2048. Channel-wise analysis: 32 channels sampled per expert over four random seeds. Expert-wise analysis: all activations of an expert pooled. Distributions are standardised and compared with N(0,1) by an ℓ1 distance that the paper calls full-range and does not define further.

Table 12 (channel-wise / expert-wise):

| Model | Units | Mean L1 to N(0,1) | Median L1 to N(0,1) | Fraction with L1 < 0.05 |
|---|---|---|---|---|
| Mixtral 8×7B | 32,768 channels / 256 experts | 0.020 / 0.030 | 0.020 / 0.020 | 0.99 / 0.92 |
| DeepSeek-MoE-16B-Base | 228,096 channels / 1,782 experts | 0.018 / 0.015 | 0.016 / 0.012 | 0.98 / 0.99 |
| Phi3.5-MoE | 65,536 channels / 512 experts | 0.0256 / 0.029 | 0.022 / 0.023 | 0.95 / 0.90 |

[my arithmetic] The unit counts are consistent with the setup: 256 = 32×8, 512 = 32×16, 1,782 = 27×66 (27 MoE layers after the dense first layer), and channels = experts × 32 × 4. Fig. 5 (p.13, Mixtral) overlays the standardised densities on the Gaussian. In the rendered figure both empirical curves peak above the reference, more so in the expert-wise panel [my reading; no values printed].

**ρ as a proxy for expert performance (A.3, p.13).** Three randomly selected Mixtral layers; all other layers unchanged; all 28 expert pairs of the target layer evaluated with both routing weights fixed to 0.5; an expert's score is the mean downstream performance over the seven pairs containing it; Spearman correlation between ρ and that score (Table 13):

| Layer | Spearman correlation |
|---|---|
| 1 | -0.67 |
| 7 | -0.57 |
| 11 | -0.43 |
| Average | -0.56 |

### Efficiency (Fig. 4, p.9; text p.8; setup p.14)

- Reported: a 1.39× to 1.48× speedup of expert computation over FP16 across the three budgets, with higher TFLOPS (p.8). TFLOPS values are not printed. [my reading] As rendered, the right-hand TFLOPS axis ticks read 100, 90, 70, 80, 60 from top to bottom, so two tick labels look swapped.
- Setup: actual Mixtral routing on 128 WikiText2 sequences of length 512; each expert runs on its routed token count with an INT1, INT2 or INT3 times FP16 weight-only GEMM kernel according to its assigned bits; FP16 baseline under the same routing; one RTX 3090 24GB; 10 warm-up iterations and 30 repetitions; attention and MoE routing/dispatch excluded; TFLOPS computed from expert-MLP FLOPs and measured kernel time. The protocol is said to follow MxMoE's kernel-level evaluation; where the kernels come from is not stated.
- No timing for any other allocator's bit mix, no end-to-end tokens/s, and no table of quantized model sizes. [my arithmetic] 46.7B parameters at 2.54 / 2.05 / 1.57 bits is about 14.8 / 12.0 / 9.2 GB before FP16 embeddings and quantizer metadata, against 96.8 GB in Table 14. Fig. 1a draws a Size (GB) line without values. [Cross-check] `MC-MoE.md` records the PMQ paper's sizes for the same three budgets on Mixtral, quantizer parameters included: 16.24 / 13.41 / 10.82 GB against 96.80 GB at 16 bits (its Table 4).

## Ablations and sensitivity

### Metric, allocator, error term, granularity (Mixtral; Sec. 4.3 pp.7-8; App. A.6-A.7 pp.16-17)

Per-task rows. The last two columns are the C.S Avg. and Avg. of Tables 7 and 8, where printed.

| Bits | Variant | Tables | MMLU | PIQA | ARC-e | ARC-c | BoolQ | HellaS. | Wino. | MathQA | Avg. | C.S Avg. | Avg. (T7/T8) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2.54 | PMQ (routing metric, ILP) | 1 | 56.4 | 80.5 | 77.1 | 51.3 | 82.5 | 79.0 | 74.0 | 39.2 | 67.5 | - | - |
| 2.54 | routing metric, minimax | 5 | 58.6 | 81.2 | 78.0 | 52.2 | 82.2 | 79.5 | 74.0 | 35.7 | 67.7 | - | - |
| 2.54 | ρ metric, PMQ allocation | 6 | 57.6 | 79.5 | 78.4 | 51.9 | 83.5 | 78.8 | 72.4 | 36.4 | 67.3 | - | - |
| 2.54 | error only, minimax | 21, 7 | 58.3 | 80.0 | 79.0 | 51.4 | 83.9 | 79.0 | 75.0 | 35.8 | 67.8 | 69.2 | 63.7 |
| 2.54 | Colla-Q per linear layer | 22, 8 | 57.9 | 80.6 | 80.7 | 53.4 | 84.9 | 78.8 | 74.7 | 36.4 | 68.4 | 69.9 | 63.9 |
| 2.54 | Colla-Q (per expert) | 1, 7, 8 | 59.4 | 80.5 | 79.8 | 54.0 | 84.7 | 78.5 | 74.9 | 36.5 | 68.5 | 69.8 | 64.6 |
| 2.05 | PMQ (routing metric, ILP) | 1 | 46.8 | 79.2 | 73.1 | 48.4 | 80.6 | 75.0 | 71.3 | 31.8 | 63.3 | - | - |
| 2.05 | routing metric, minimax | 5 | 45.5 | 77.6 | 74.9 | 47.2 | 82.8 | 74.8 | 71.6 | 32.0 | 63.3 | - | - |
| 2.05 | ρ metric, PMQ allocation | 6 | 49.3 | 77.4 | 72.7 | 45.2 | 81.7 | 73.3 | 71.5 | 33.9 | 63.1 | - | - |
| 2.05 | error only, minimax | 21, 7 | 49.9 | 78.2 | 73.6 | 47.8 | 83.0 | 73.2 | 72.1 | 32.7 | 63.8 | 65.8 | 57.8 |
| 2.05 | Colla-Q per linear layer | 22, 8 | 49.1 | 78.3 | 72.2 | 45.2 | 81.7 | 72.8 | 72.8 | 33.0 | 63.1 | 65.1 | 57.1 |
| 2.05 | Colla-Q (per expert) | 1, 7, 8 | 52.9 | 77.8 | 74.9 | 46.4 | 83.3 | 72.4 | 72.0 | 32.3 | 64.0 | 65.6 | 59.3 |
| 1.57 | PMQ (routing metric, ILP) | 1 | 32.3 | 72.4 | 62.5 | 37.9 | 73.6 | 63.2 | 66.4 | 26.8 | 54.5 | - | - |
| 1.57 | routing metric, minimax | 5 | 33.1 | 70.3 | 63.9 | 36.8 | 71.4 | 59.8 | 67.2 | 26.5 | 53.6 | - | - |
| 1.57 | ρ metric, PMQ allocation | 6 | 34.2 | 72.1 | 59.1 | 36.2 | 72.3 | 61.3 | 63.4 | 27.2 | 53.2 | - | - |
| 1.57 | error only, minimax | 21, 7 | 35.7 | 70.3 | 63.0 | 34.0 | 76.0 | 58.1 | 64.1 | 26.2 | 53.4 | 56.0 | 45.8 |
| 1.57 | Colla-Q per linear layer | 22, 8 | 34.1 | 71.1 | 61.8 | 34.5 | 63.1 | 56.6 | 65.8 | 27.2 | 51.8 | 54.3 | 44.2 |
| 1.57 | Colla-Q (per expert) | 1, 7, 8 | 36.6 | 71.0 | 63.1 | 36.2 | 75.8 | 59.8 | 66.2 | 26.9 | 54.5 | 57.0 | 46.8 |

FP16 reference in Tables 7 and 8: MMLU 67.8, C.S Avg. 73.0 (printed as 73 in Table 8), Avg. 70.4.

Eight-task averages of every variant, including the two ILP-only tables (Table 19, p.16; Table 20, p.16):

| Metric in the loss | Allocator | 2.54 | 2.05 | 1.57 | Source |
|---|---|---|---|---|---|
| PMQ routing-based | PMQ ILP | 67.5 | 63.3 | 54.5 | Table 19 (PMQ itself, Table 1) |
| PMQ routing-based | minimax greedy | 67.7 | 63.3 | 53.6 | Tables 5, 19 |
| activation entropy | PMQ ILP | 67.3 | 63.1 | 53.2 | Tables 6, 19 |
| activation entropy | Direct ILP on the minimax objective | 65.9 | 61.7 | 52.9 | Table 20 |
| none (error only) | minimax greedy | 67.8 | 63.8 | 53.4 | Table 21 |
| activation entropy | minimax greedy (Colla-Q) | 68.5 | 64.0 | 54.5 | Tables 1, 19, 20 |

The exact loss used in the crossed cells (PMQ metric under minimax, activation entropy under PMQ's ILP) is not written out.

[Cross-check] For reference, `MC-MoE.md` records PMQ's own program (its Eq. 4): minimise the sum over experts of frequency^α × routing-weight^β × (output error at the chosen bit-width)^γ over the bit choices {1, 2, 3}, with an equality budget per block and at least one 3-bit and one 2-bit expert per block. Eq. 8 of this paper is a simplified rendering of it (inequality budget, no at-least-one constraints). PMQ's cost already has the form weight × quantization output error, so Eq. 10 differs from it in the weight (ρ in place of the routing terms) and in taking the maximum instead of the sum. Whether the crossed cells keep PMQ's two extra constraints is not stated.

What the numbers say [my arithmetic on eight-task averages]:

- Neither component helps reliably on its own. Activation entropy under PMQ's ILP is below PMQ at every budget (-0.2, -0.2, -1.3). Minimax with PMQ's metric is +0.2, 0.0, -0.9 against PMQ. Only the combination is ahead (+1.0, +0.7, 0.0). Caveat [Cross-check, see Experimental setup]: the PMQ-metric / ILP cell (67.5 / 63.3 / 54.5) is the PMQ paper's published number while the other three cells are this paper's runs, so every contrast against that cell crosses pipelines. The main text shows the two favourable contrasts: Table 5 (ρ against the routing metric, both under minimax: +0.8, +0.7, +0.9) and Table 6 (minimax against PMQ's ILP, both with ρ: +1.2, +0.9, +1.3). The full 2×2 is only in App. A.6, which concedes that gains with the PMQ metric are less consistent (p.16).
- Error-only minimax uses neither ρ nor any explicit routing statistic (but see open question 1), and it already matches or beats PMQ at 2.54 and 2.05 bits (67.8 vs 67.5; 63.8 vs 63.3). It loses at 1.57 (53.4 vs 54.5). ρ adds +0.7, +0.2, +1.1 on top. On the seven non-MMLU tasks at 2.05 bits ρ slightly hurts (C.S Avg. 65.6 vs 65.8, Table 7).
- Under minimax, PMQ's routing metric (67.7 / 63.3 / 53.6) does about as well as no weight at all (67.8 / 63.8 / 53.4).
- Direct ILP on the Colla-Q minimax objective is the worst variant at every budget (65.9 / 61.7 / 52.9): 1.6 to 2.6 below the greedy on the same objective and budget, and below the sum-objective ILP with the same metric (67.3 / 63.1 / 53.2). By the argument in Mathematics the greedy attains the optimal value of Eq. 9 whenever the loss is non-increasing in bits, so an exact ILP on the same problem reaches the same objective value. The accuracy gap therefore cannot come from the objective value. Either the two allocations tie on the maximum loss and differ elsewhere (the maximum pins only the bottleneck expert, and with an inequality budget an ILP has no reason to spend leftover bits, whereas the greedy keeps raising the next-worst expert; with an equality budget, as in PMQ's own program per `MC-MoE.md`, the solver must spend the bits but is still indifferent about where once the bottleneck is fixed), or the ILP was formulated differently. The paper gives no formulation and explains the gap only as one-shot optimisation versus repeated allocation to the worst expert (pp.16-17). Either way Eq. 9 alone does not determine the result; the greedy's secondary behaviour does.
- Granularity: expert-level minus linear-layer-level is +0.1, +0.9, +2.7 on the eight-task mean and +0.7, +2.2, +2.6 on Table 8's own Avg., where MMLU carries half the weight (MMLU alone: +1.5, +3.8, +2.5). At 2.54 bits the eight-task result is a tie (each variant wins four of the eight tasks), and the linear-layer variant has the higher C.S Avg. (69.9 vs 69.8, Table 8). At 1.57 bits about 1.6 of the 2.7 points come from BoolQ alone (63.1 vs 75.8).
- Not ablated: $b_{max}$, the starting bit-width, the calibration size, the error definition (summed or averaged, routed tokens or all), and the effect of the 4-bit routers.

### Calibration-set sensitivity (Sec. 4.2 p.7; App. A.5 pp.14-16)

Table 4 (p.7): mean cosine similarity, times 100, of each calibration set's metric vectors to those of the other three sets (Eq. 12):

| Calibration set | Mixtral PMQ | Mixtral Ours | Phi3.5 PMQ | Phi3.5 Ours |
|---|---|---|---|---|
| C4 | 86.0 | 98.8 | 72.1 | 94.0 |
| Math | 85.5 | 98.5 | 46.3 | 91.7 |
| French | 86.0 | 98.2 | 57.8 | 91.6 |
| QA | 72.0 | 98.9 | 72.7 | 94.8 |

Pairwise values printed in the cells of Fig. 7 (p.16), read from the rendered page:

| Pair | Mixtral PMQ | Mixtral Ours | Phi3.5 PMQ | Phi3.5 Ours |
|---|---|---|---|---|
| C4 - Math | 92.2 | 98.6 | 49.4 | 91.4 |
| C4 - French | 96.7 | 98.3 | 74.6 | 93.1 |
| C4 - QA | 69.0 | 99.5 | 92.3 | 97.3 |
| Math - French | 89.4 | 98.0 | 31.3 | 89.1 |
| Math - QA | 75.0 | 98.8 | 58.1 | 94.5 |
| French - QA | 72.0 | 98.4 | 67.6 | 92.5 |

Table 18 (p.16; plotted as Fig. 3, p.7): 1.57-bit models, bit allocation calibrated on each set, zero-shot accuracy on three test sets:

| Method | Calibration | Mixtral MathQA | Mixtral Lambada_mul_fr | Mixtral BoolQ | Mixtral Avg. | Phi3.5 MathQA | Phi3.5 Lambada_mul_fr | Phi3.5 BoolQ | Phi3.5 Avg. |
|---|---|---|---|---|---|---|---|---|---|
| PMQ | C4 | 26.8 | 23.8 | 67.8 | 39.4 | 19.4 | 0.8 | 50.6 | 23.6 |
| PMQ | Math | 27.0 | 22.9 | 68.2 | 39.4 | 22.1 | 0.1 | 54.0 | 25.4 |
| PMQ | French | 25.4 | 25.7 | 72.1 | 41.1 | 19.3 | 4.4 | 51.6 | 25.1 |
| PMQ | QA | 25.8 | 21.3 | 76.2 | 41.1 | 20.3 | 0.6 | 57.3 | 26.1 |
| Ours | C4 | 26.9 | 26.8 | 76.5 | 43.5 | 22.7 | 6.8 | 60.6 | 30.0 |
| Ours | Math | 27.3 | 26.4 | 77.8 | 43.8 | 23.0 | 6.3 | 60.8 | 30.0 |
| Ours | French | 27.2 | 26.9 | 77.8 | 44.0 | 22.1 | 6.6 | 61.3 | 30.0 |
| Ours | QA | 27.1 | 26.3 | 77.6 | 43.7 | 22.2 | 6.5 | 61.5 | 30.0 |

Reading:

- PMQ does best with matched calibration in all six model-task columns: Mixtral MathQA 27.0 against 25.4-26.8, French 25.7 against 21.3-23.8, BoolQ 76.2 against 67.8-72.1; Phi3.5 MathQA 22.1 against 19.3-20.3, French 4.4 against 0.1-0.8, BoolQ 57.3 against 50.6-54.0. Its spread across calibration sets reaches 8.4 points (Mixtral BoolQ).
- Colla-Q's spread across calibration sets is at most 1.3 points (Mixtral BoolQ, 76.5-77.8). Colla-Q with any calibration set is at or above PMQ with matched calibration in five of the six columns; the exception is Mixtral MathQA (C4-calibrated Colla-Q 26.9 against Math-calibrated PMQ 27.0).
- Colla-Q shows the same matched-calibration pattern in miniature: its best cell is the matched one in four of the six columns (Mixtral MathQA and French, Phi3.5 MathQA and BoolQ), by 0.1 to 0.3 points [my arithmetic].
- Scope: 1.57 bits only, Mixtral and Phi3.5 only, PMQ as the only comparison, one run per cell. DeepSeek and MxMoE are absent.
- Only the allocation data changes. GPTQ's own calibration stays on WikiText2 in all experiments (p.6), so this is robustness of the allocation statistic, not of the whole pipeline.
- Table 4 measures similarity of the metric vectors (ρ for Colla-Q), not of the loss ρ × error and not of the resulting bit allocations. The text asserts that the bit-width configurations are consistent (p.7) but reports no agreement between allocations. Cosine similarity between positive vectors with a small relative spread is near 1 whatever their ordering, and ρ lies in [0,1]. Rank correlation, or the share of experts whose bit-width changes, would be the relevant measure. Neither is given.
- [my reading] High stability is what the structure of ρ predicts: $1-\rho$ is the share of output variance in the per-channel mean pattern, which is more a property of the expert's weights than of the token mix.
- Fig. 6 (p.15) shows both metrics as heatmaps per calibration set. [my reading] For Phi3.5 the PMQ panels differ visibly between calibration sets and the Colla-Q panels look alike; for Mixtral the difference is not obvious by eye. No values are printed.

**Table 18 does not agree with the main tables.** Its C4 rows are the main-experiment configuration (C4 allocation, 1.57 bits), yet:

| Model, method | Task | Main table | Table 18, C4 row |
|---|---|---|---|
| Mixtral, PMQ | MathQA | 26.8 (Table 1) | 26.8 |
| Mixtral, PMQ | BoolQ | 73.6 (Table 1) | 67.8 |
| Mixtral, Colla-Q | MathQA | 26.9 (Table 1) | 26.9 |
| Mixtral, Colla-Q | BoolQ | 75.8 (Table 1) | 76.5 |
| Phi3.5, PMQ | MathQA | 19.4 (Table 17) | 19.4 |
| Phi3.5, PMQ | BoolQ | 50.6 (Table 17) | 50.6 |
| Phi3.5, Colla-Q | MathQA | 20.7 (Table 17) | 22.7 |
| Phi3.5, Colla-Q | BoolQ | 54.6 (Table 17) | 60.6 |

Four of the eight cells differ and the paper does not comment. If Table 18 comes from separate runs (the C4 sample is random and no seed is given), then run-to-run variation on a single task is up to 6 points, larger than every average gap in Tables 1 and 2. If not, one of the tables contains errors. All four differing cells are more favourable to Colla-Q in Table 18 than in the main tables (PMQ 5.8 lower; Colla-Q 0.7, 2.0 and 6.0 higher). [my arithmetic] With the main-table values the C4-row averages would be 41.4 instead of 39.4 (Mixtral PMQ), 43.2 instead of 43.5 (Mixtral Colla-Q) and 27.4 instead of 30.0 (Phi3.5 Colla-Q).

[Cross-check, see Experimental setup] One of the four mismatches has a separate explanation. Table 1's Mixtral PMQ row is the PMQ paper's published row, whereas Table 18's PMQ rows vary the calibration set and must be this paper's own runs, so 73.6 against 67.8 on BoolQ is most plausibly published PMQ against reproduced PMQ (the PMQ paper has no calibration-set study to copy from). The three Colla-Q mismatches have no such explanation. For Phi3.5 the asymmetry is plain: the PMQ C4 row repeats Table 17 exactly (19.4, 50.6) while the Colla-Q C4 row does not (22.7 against 20.7, 60.6 against 54.6).

## Limitations

### Stated by the authors (Limitations section, p.9)

- Weight-only quantization. Joint weight-activation quantization is left as future work.
- Three backbones only, 16B to 46.7B parameters. Newer and much larger MoE models (above 100B) are not evaluated because of compute cost.
- The efficiency analysis covers expert GEMM kernels only. Expert dispatch, memory movement and small-GEMM scheduling are not measured, and end-to-end runtime optimisation remains open. Sec. 4.3 (p.9) also says the analysis is about expert computation, not end-to-end inference.

### Mine

Theory and method

- The motivating derivation has a gap. With uniform gates Eq. 2 is constant under the constraint, and Eq. 3 squares the error without justification. A conserved error sum has no counterpart in a bit-budget problem.
- Eq. 2 drops routing frequency by assumption. App. A.1 checks only the conditional mean gate, which is close to 1/k by construction when gates are renormalised.
- Eq. 10 equalises ρ × error, not error, so the algorithm does not implement the equal-error condition that motivates it.
- ρ rewards experts whose output is a token-independent vector, and it is blind to output scale and to quantization. Its only validation is Table 13: eight experts per layer, three layers that all sit in the first twelve of 32, correlations of -0.43 to -0.67, no p-values. [FROM MEMORY] With n = 8 the two-sided 5% critical value for Spearman's coefficient is 0.738, so none of the three is significant on its own; the one-sided 5% value is 0.643, which only layer 1 passes. The intervention forces one fixed pair of experts to serve every token, which measures how generic an expert is, not how good it is on its own tokens. The downstream metric is not named.
- The Gaussianity check (Table 12) standardises each distribution first, so it tests shape only, and ρ does not need it.
- Under the textbook error model the sum and minimax objectives give the same allocation, and Table 20 shows that solving the minimax objective directly is the worst variant. The gain is tied to the greedy procedure and the low-bit regime, not to the stated objective.
- The premise that experts are unusually sensitive to low-bit quantization rests on a citation to HAWQ (p.1, p.10), not on an MoE measurement. The paper never shows what degrading a single expert does to the model.
- Fig. 1b's evidence of balanced expert performance is measured by the paper's own metric, on an unscaled axis, against a baseline with randomly assigned bit-widths (p.1).

Experimental evidence

- No seeds, repeats, variance or confidence intervals for any accuracy number. Gaps to PMQ on the eight-task average are 0.0 to 2.4 points, about 1.0 on average over the nine model-budget cells [my arithmetic]. Table 18 against Tables 1 and 17 suggests single-task noise of several points.
- Accuracy-only evaluation: eight multiple-choice or yes/no tasks, MMLU 5-shot, and Lambada_mul_fr word prediction in Table 18. No perplexity and no generation task, so the results cannot be lined up against the perplexity-based papers in this project.
- Many low-bit cells are at chance (see Results). At 1.57 bits Phi3.5 is a broken model under every method (40.9 average against 69.3).
- The Mixtral lead over PMQ comes from MMLU. On the other seven tasks Colla-Q leads only at 2.54 bits, and the MMLU lead roughly halves under 5-shot evaluation at 2.54 and 2.05 bits and nearly vanishes at 1.57 (+3.0 / +6.1 / +4.3 to +1.3 / +3.4 / +0.7, Table 15).
- [Cross-check, see Experimental setup and Results] On Mixtral the PMQ rows of Tables 1 and 15 and the PMQ / ILP cell of Table 19 are the PMQ paper's published numbers, not runs in this paper's pipeline, and the two pipelines differ on the unquantized model by up to 2.5 points per task. The Mixtral gaps of +1.0 / +0.7 / 0.0 are therefore cross-pipeline differences. On DeepSeek and Phi3.5, where the gaps are larger, PMQ is the authors' reproduction and no published number exists to check it against.
- Baselines are not matched, although the paper calls its MxMoE comparison fair on the grounds of 4-bit attention and gating and r = 1 (pp.13-14). Calibration data differ (C4 for PMQ and Colla-Q allocation; WikiText2 at length 2048 for MxMoE, BSP and OA-GPTQ). Bit menus differ (BSP and OA-GPTQ use 2 and 4 bits; Colla-Q experts use 1 to 3). Shared-expert handling on DeepSeek differs by method (pp.13-14). BSP and OA-GPTQ exist only at 2.54 bits and mix copied and reproduced numbers without marking them. Their zero-shot MMLU on Mixtral (30.3, 25.1) and their 5-shot MMLU (58.1, 51.7) differ by about 27 points, where FP16 and the other 2.54-bit rows differ by 2.8 to 4.8 and the lower-budget rows by -2.5 to +7.9. That suggests the two tables do not describe the same quantized models [my inference]; few-shot prompts rescuing a model that sits near the 25% chance level zero-shot is the other possibility, and the paper gives no way to tell. Uniform quantization is reported for Mixtral only.
- No comparison with any low-bit method outside the MoE-allocation family (vector quantization, rotation-based, binarization-aware) at equal size.
- The average-bit labels are not derived for DeepSeek and Phi3.5. Quantizer side information is neither counted nor discussed.
- Allocation overhead is unreported, although Algorithm 1 needs GPTQ output errors at several bit-widths per expert. Quantization time and hardware are unreported.
- The speedup is for expert GEMM kernels alone with dispatch excluded (the authors say so themselves, p.9), has no comparison with another allocator's bit mix, and its TFLOPS values exist only as a plot with a mislabelled axis.
- Calibration robustness is shown at one budget, on two models, against one baseline, with the Hessian calibration held fixed. Splits for the MathQA, BoolQ and Lambada_mul_fr calibration data are not given, so matched-calibration cells may overlap test items. That would inflate the baseline's best cells, not Colla-Q's.
- Bits are never traded across blocks. $b_{max}$, $B_{total}$ and the error definition in Eq. 10 are neither specified nor ablated.

Claims the tables do not support, or support only in part

- The text says the method shows almost no average drop at 2.54 bits on Mixtral and DeepSeek (pp.6-7). The eight-task average falls from 72.4 to 68.5 on Mixtral and from 61.7 to 59.5 on DeepSeek; Mixtral MMLU falls from 67.8 to 59.4.
- The text says the activation-entropy metric compares favourably with the routing-based metric (p.7). The sentence is about Table 5 and holds there, under minimax. Under PMQ's ILP the order reverses at all three budgets (Table 19: 67.3 / 63.1 / 53.2 against 67.5 / 63.3 / 54.5). The appendix prints that table and calls the two components complementary (p.16) but does not state the reversal.
- The text says the combined objective improves at every budget, with the larger gain at the lowest budget (p.8). Supported in part. Both averages improve at every budget. The gain is largest at 1.57 bits on the eight-task mean (+0.7, +0.2, +1.1) and on C.S Avg. (+0.6, -0.2, +1.0), but on Table 7's own Avg. it is largest at 2.05 bits (+0.9, +1.5, +1.0), and C.S Avg. at 2.05 bits goes down.
- The text says expert-level allocation is better at every budget (p.8). Supported: +0.7, +2.2, +2.6 on Table 8's Avg. and +0.1, +0.9, +2.7 on the eight-task mean. At 2.54 bits the support is thin: the Table 8 margin comes from MMLU, the eight-task margin is 0.1, and the linear-layer variant is ahead on C.S Avg. and wins four of the eight tasks.
- The abstract claims improved overall performance. On Mixtral at 1.57 bits Colla-Q ties PMQ. The body is more careful: it says the method performs favourably across most average bit-width settings (p.6).
- App. A.5 says the method operates without dependence on the particular calibration set (p.14). Table 18 shows small but non-zero variation, and the GPTQ calibration set was never varied.
- App. A.1 and A.3 conclude that their checks support the uniform-gate assumption and the ordering by ρ (pp.12-13). See the theory bullets above.
- The conclusion says Colla-Q minimises the performance loss from quantization (p.9). Read literally that is an optimality claim. The method is a heuristic, and the tables show a smaller loss than the baselines, not a minimum.

Internal inconsistencies

- Table 18's C4 rows against Tables 1 and 17: four of eight cells differ (table above).
- Table 1, PMQ at 1.57 bits: the eight task scores average 54.39, the printed Avg. is 54.5 (also 54.5 in Table 19). Rounding of the task scores can move the mean by at most 0.05, so one printed number is off by 0.1. Colla-Q's row averages 54.45, so the printed tie stands either way [my arithmetic]. [Cross-check] The discrepancy is inherited: the PMQ paper prints 54.49 for cells that average 54.36 (`MC-MoE.md`, confirmed in `ptq/inbox/text/MC-MoE.txt`).
- Table 18, Colla-Q with C4 calibration on Mixtral: the three cells average 43.40 and the printed Avg. is 43.5, exactly at the limit of what rounding allows [my arithmetic].
- Two definitions of Avg. are used without warning (eight-task mean; mean of MMLU and C.S Avg.). The Mixtral FP16 reference is 72.4 or 70.4 accordingly.
- p.2 groups Li et al. 2024 with methods that count routing frequency. p.13 describes the two Li et al. baselines that were actually run (BSP, OA-GPTQ) as an activation-similarity block predictor and a weight-outlier scorer.
- p.6 says GPTQ calibration is WikiText2 in all experiments; p.14 says PMQ and Colla-Q use C4 as "the calibration dataset". This is loose wording, not a contradiction: p.5 says the C4 sample determines the bit-width allocation, so C4 is for allocation and WikiText2 for the Hessians. What stays unstated is which set the error term of Eq. 10 uses. [Cross-check] The "all experiments" of p.6 cannot cover the Mixtral PMQ rows, which are the PMQ paper's published numbers; `MC-MoE.md` records C4 for that paper's allocation and no separately stated GPTQ data.
- Notation: $B_{max}$ against $b_{max}$; $\mathcal C$ for channels and for candidates; $\bar g_e(\mathbf x)$ with an argument; approximate equality in Eq. 4; proportionality in Eq. 6; Table 8 prints 73 where Table 7 prints 73.0; one four-decimal entry (0.0256) in Table 12.
- Fig. 4's TFLOPS axis ticks appear out of order as rendered.

## Relation to other work in this project

Of the three MoE allocators the paper compares against, PMQ has a note (`MC-MoE.md`, with its journal extension in `MCSharp.md`). MxMoE and QuantMoE-Bench have none, so their numbers are known to this project only through this paper's and the PMQ paper's reproductions. Other MoE-specific notes are `MoEQuant.md` and `EAQuant.md`. `QuaRot.md`, `TaskStratifiedScaling.md` and `ZipCal.md` each list MoE as not covered. (This paragraph and the next four bullets come from the verification pass. The earlier text said none of the three allocators had a note and called Colla-Q the first MoE-specific method in the notes.)

- **MC-MoE / PMQ (`MC-MoE.md`)**: the main baseline, and the same setting: experts at 1 to 3 bits (stated there; inferred for Colla-Q, see Algorithm), attention and gating at 4 bits, 128 C4 sequences for the allocation, the same eight tasks, the same 2.54 / 2.05 / 1.57 labels (20 / 16 / 12 bits per Mixtral block). PMQ's cost is routing frequency and routing weight times a per-expert output error, summed over experts and solved as a small ILP with an equality budget and two at-least-one constraints. Colla-Q swaps the weight for ρ and the sum for a maximum. This paper's Mixtral PMQ rows are that paper's printed numbers (27 cells of Table 1, 3 of Table 15), while the two papers' FP16 rows differ by up to 2.5 points per task. `MC-MoE.md` decodes PMQ's allocations as close to a 3-bit / 1-bit split of the experts, and it notes single-task noise of several points with no variance reported. Both bear on how much the +1.0 / +0.7 / 0.0 gaps here can carry.
- **MC# (`MCSharp.md`)**: the journal extension of PMQ. Its Mixtral 8×7b PMQ results are recorded there as identical to the conference version cell for cell. Colla-Q cites only the conference paper (p.10).
- **MoEQuant (`MoEQuant.md`)**: goes the other way on routing. It weights each token's reconstruction error by its gate score (a gate-weighted GPTQ Hessian) and balances expert usage in the calibration text, at 4-bit and 3-bit weights. Colla-Q argues against routing-weighted importance at 1.5 to 2.5 bits. Neither paper tests the other's idea, and Eq. 10 here leaves open whether Colla-Q's error is gate-weighted at all.
- **EAQuant (`EAQuant.md`)**: weight-and-activation PTQ of MoE models that treats the router as sensitive and keeps it at W8A8 in its main tables. Colla-Q quantizes routers to 4 bits with no ablation (p.14).
- **GPTQ (`GPTQ.md`)**: Colla-Q changes nothing in the quantizer. GPTQ's layer objective $\|WX-\hat WX\|_2^2$ produces the per-expert output error that Algorithm 1 ranks. `GPTQ.md` records calibration on 128 C4 segments of 2048 tokens and no calibration-sensitivity evidence. Colla-Q moves the Hessian data to WikiText2 (p.6) and also never varies it.
- **BAQ (`BAQ.md`)**: the closest relative. BAQ derives reverse water-filling for bits inside a layer and states an equal-loss principle (its Eq. 7) as the optimum of a sum objective. Colla-Q presents equal loss as a new minimax criterion; under the same error model the two coincide (see Mathematics). Differences: BAQ allocates per column from Hessian sensitivities with a closed form, Colla-Q per expert from measured GPTQ errors with integer greedy steps. Both keep budgets local (per layer in BAQ, per MoE block here); `BAQ.md` notes that BAQ's attempt at one global reference loss degraded results. `BAQ.md` also notes that BAQ's gain disappears after incoherence processing because sensitivities equalise. Whether expert-level gains survive rotations is untested here.
- **Q-Palette (`Q-Palette.md`)**: closed-form allocation under a Gaussian rate-distortion model with loss-linearised per-layer sensitivities and fractional-bit quantizers (its Theorem 3.1). Colla-Q is restricted to integer bits 1 to 3 per expert and to a local output-error proxy.
- **AMQ (`AMQ.md`)**: per-linear-layer search over 2, 3 and 4 bits on dense LLMs with an end-to-end JSD objective. Its one-shot and greedy baselines lose to search (its Tables 11-12), and its gains over uniform quantization concentrate below about 3 bits. Colla-Q is a greedy allocator on a local objective in exactly that low-bit regime and is not compared with any search or end-to-end objective. AMQ varied the calibration set only for its pruning step; Colla-Q's Table 18 is a more direct test of how allocation responds to calibration data, at one budget.
- **SliM-LLM (`SliMLLM.md`)**: mixed precision within a layer (groups at N-1, N, N+1 bits) on top of GPTQ. It reports Mixtral 8×7B at 2 bits by WikiText2 perplexity (GPTQ 16.38, SliM-LLM 7.44; its Table 11). Colla-Q also mixes 1, 2 and 3 bits around a mean, at expert level, and reports no perplexity, so the two cannot be compared. Three SliM-LLM authors (Wei Huang, Shiming Zhang, Xiaojuan Qi) also appear in the PMQ reference on p.10.
- **AQLM (`AQLM.md`)**: reports Mixtral 8×7B at about 2 bits with vector quantization: 1.98 bits, zero-shot average 67.68 against FP16 72.33 on its five-task suite, and QuIP# at 2.01 bits with 66.34 (its Table 3). The task suites differ, so these are not comparable with Colla-Q's 64.0 against 72.4 at 2.05 bits, but they show the baseline class that is missing here. `AQLM.md` also records that the Mixtral router was left unquantized there because quantizing it was found harmful. Colla-Q quantizes routers to 4 bits (p.14) with no ablation.
- **EvaluatingQuantizedLLMs (`EvaluatingQuantizedLLMs.md`)**: finds Mixtral more quantization-sensitive than Falcon-40B/180B, and finds no benefit from keeping the Mixtral gate in FP16 at the bit-widths it tests. The first agrees with this paper's premise at model level. The second disagrees with AQLM's remark. Colla-Q settles neither.
- **AWQ (`AWQ.md`)**: its Fig. 8(b) is the template for Table 18: calibrate on one domain, test on another, compare the mismatch penalty of two methods. AWQ did it for the quantizer (GPTQ against AWQ). Colla-Q does it for the allocation statistic (routing-based against a variance ratio).
- **Calibration studies (`CalibrationOutliers.md`, `FragCal.md`, `ZipCal.md`)**: `CalibrationOutliers.md` reports that modern models are largely insensitive to the calibration set under 4-bit GPTQ and AWQ. `FragCal.md` reports that calibration composition matters below 4 bits. Table 18 adds a third mechanism at 1.57 bits: the calibration set can enter through the bit allocation (PMQ's Mixtral BoolQ moves from 67.8 to 76.2 across calibration sets) even with the Hessian data fixed. `FragCal.md` also supplies the noise yardstick this paper lacks: a typical seed SD of about 0.24 points on its ten-task average for GPTQ at 3 bits (its Table 27), and SDs of 0.30 and 0.39 points on ARC-C in its Mixtral-8x7B-Instruct 3-bit probe. Those are a different pipeline and bit-width, but they put single-task differences under about a point in doubt.
- **QUIK (`LLM-Mixed.md`)**: assigns precision by layer role (down-projections at 8 bits) and locates the sensitivity in down-projection activations. Colla-Q's linear-layer ablation (Table 8) finds no gain from per-layer bits inside experts, but under weight-only quantization, where QUIK's mechanism does not apply.
- **QuantizationSurvey (`QuantizationSurvey.md`)**: its Fig. 1 deployment example treats MoE and dense parts at different precisions (MoE W4A8, dense W8A8). Colla-Q works at 1 to 3 bits for experts, far below that operating point, and weight-only.

What it adds: an MoE-specific allocation rule that needs no routing-frequency or routing-weight statistics and no labels; evidence that a greedy bottleneck rule on measured GPTQ errors matches a routing-weighted ILP at 2 to 2.5 bits (against PMQ's published numbers, so across pipelines); a calibration-shift test for bit allocation. What it contradicts: PMQ's premise that routing statistics should drive expert bits, though only under the minimax allocator (Table 19).

## Open questions and research hooks

1. **What does the error term contain?** If the squared norm in Eq. 10 is summed over the tokens routed to an expert, it grows with routing count and the error term is a routing-frequency weighting in disguise. Error-only minimax (Table 7) would then be close to a frequency-weighted allocator, which would explain why it matches PMQ. Test: per-token normalisation on and off, and the correlation between each expert's error term and its routing count.
2. **Does any proxy predict block quality?** A Mixtral block has $3^8=6561$ allocations, so those meeting a budget can be enumerated. For each one measure the true block-output error (or end-to-end KL) and compare with max ρ·err, Σ ρ·err, Σ err and frequency-weighted Σ err. This tests Eq. 9 against Eq. 8 and against PMQ's weighting with no solver in the loop.
3. **Explain Table 20.** Count the minimax-optimal allocations per block and the accuracy spread among them. If the spread is large the criterion is under-determined, and a leximin (sorted-loss) objective is the honest statement of what the greedy does.
4. **Sum against minimax on one loss table.** Run exact marginal-analysis greedy for the sum and Algorithm 1 for the maximum on the same measured $\mathcal L_e(b)$. They differ only where errors do not fall by a constant factor per bit. Report the measured ratios $\mathcal L_e(1)/\mathcal L_e(2)$ and $\mathcal L_e(2)/\mathcal L_e(3)$ per expert; that quantity decides whether the two objectives ever disagree.
5. **Is ρ doing anything?** Report per-block ρ ranges, the rank correlation of ρ across calibration sets (not cosine), a shuffled-ρ control (permute ρ within each block), and the share of experts whose bit-width changes between calibration sets, for PMQ and for Colla-Q.
6. **Test the weak-expert premise directly.** In each block set one expert to 1 bit and the rest to 3, choosing the expert by highest ρ, lowest ρ, highest routing frequency, lowest routing frequency, or at random. Whichever choice hurts most identifies the right importance signal. Cheap and decisive.
7. **A mean-offset fix.** $1-\rho$ is the share of an expert's output variance that sits in a constant per-channel vector. Measure how much of the quantization error is itself a constant vector, $\|\mathbb E[\boldsymbol\delta_e]\|^2/\mathbb E\|\boldsymbol\delta_e\|^2$. That part can be removed by a per-expert output bias kept in FP16 (one hidden-size vector per expert), independently of the allocation. A non-zero mean error also violates the uncorrelated-error assumption behind Eq. 2.
8. **Routing drift.** Measure top-k agreement between full-precision and quantized routing per block as bits fall, and whether the allocation changes it. Eq. 2 assumes it does not change.
9. **Cross-block budgets.** Let blocks trade bits, with losses normalised by block-output energy. Table 10 shows the first and last layers deviate most in routing behaviour; `AMQ.md` and `LLM-Mixed.md` both find that a few layers dominate sensitivity in dense models.
10. **End-to-end objective.** Replace the local expert-output error with an end-to-end KL or JSD on the calibration set (as in `AMQ.md`) and check whether a greedy or a search then beats Colla-Q.
11. **Noise floor.** Five calibration draws for PMQ and Colla-Q at each budget, with mean and SD. That decides whether the +0.7 to +1.0 average gaps on Mixtral and the Table 18 mismatches are noise. PMQ has to be rerun in the same pipeline for this: Table 1's Mixtral PMQ rows are the PMQ paper's published numbers.
12. **Shift the Hessian data too.** In Table 18 only the allocation data moves. Repeat with GPTQ calibrated on each domain, and with small allocation sets (8, 16, 32 sequences), since ρ is a second-moment statistic and should converge quickly.
13. **Stronger quantizers under the same allocation.** At the 1.57 budget at least half the Mixtral experts stay at 1 bit [my arithmetic: 12 bits over 8 experts leaves four increments]. Swap GPTQ for a binarization-aware or vector quantizer on those experts, and compare at equal size against uniform 2-bit vector quantization (`AQLM.md`).
14. **Where does the gain end?** Repeat at expert averages of 3 and 4 bits with a larger $b_{max}$. `AMQ.md` finds allocation gains vanish by 3.25 to 4 bits on dense models.
15. **Runtime.** End-to-end tokens/s with mixed 1/2/3-bit expert kernels including dispatch, against a uniform 2-bit model of the same size.

## Reproducibility

- **Code**: https://github.com/mmai-laboratory/Colla_Q (p.1). Not inspected.
- **Calibration**: allocation statistics from 128 randomly sampled C4 sequences (p.5, p.14); GPTQ from 128 WikiText2 sequences (p.6). Sequence length is not stated for either (the App. A.1/A.2 analyses and the baselines use 2048, pp.12-13).
- **Bit settings**: expert bits 1, 2 or 3 (inferred from the kernels on p.14 and the labels in Fig. 1b); attention and gating at 4-bit GPTQ; DeepSeek dense first layer at 4-bit per-channel GPTQ; shared experts at 2 bits (1.57, 2.05) or 4 bits (2.54) (p.14).
- **Evaluation**: LM Evaluation Harness, eight zero-shot tasks, MMLU 5-shot (pp.5-6). Harness version, task variants and prompt settings are not stated.
- **Baseline settings**: BSP and OA-GPTQ on WikiText2, 128 × 2048, top 25% at 4 bits and the rest at 2 bits (p.13). MxMoE on WikiText2, 128 × 2048, r = 1, attention and gating at 4 bits, shared expert not fixed (pp.13-14). PMQ on C4, 128 sequences (p.14). [Cross-check] The Mixtral PMQ rows of Tables 1 and 15 equal the PMQ paper's published values, so reproducing them means reproducing that paper's setup, not this one's.
- **Kernel benchmark**: Mixtral routing on 128 WikiText2 sequences of length 512; RTX 3090 24GB; 10 warm-up iterations, 30 repetitions (p.14).
- **Seeds**: none reported for quantization or evaluation. The only mention is four random seeds for channel sampling in App. A.2 (p.12). No repeated runs and no variance anywhere.
- **Runtime and hardware for quantization**: not reported.
- **Missing for reproduction**: $b_{max}$ and $B_{total}$ per block and model; how the average-bit labels are computed for DeepSeek and Phi3.5; the token set and normalisation in Eq. 10; whether errors and ρ use full-precision inputs or the quantized prefix; GPTQ settings (grid symmetry, grouping, damping, block size, per-channel or not apart from DeepSeek's dense layer); how 1-bit GPTQ is defined; the ILP formulations and solver behind Tables 6, 19 and 20; the downstream metric in App. A.3; the splits used for MathQA, BoolQ and Lambada_mul_fr calibration; which BSP and OA-GPTQ cells are copied and which reproduced.

## Verification log

Independent check of this note against the paper, done on 2026-12-25 by a reader who did not write the note.

**Method.** Read the page-marked text extraction in full (all 17 pages, references included) and opened all six rendered PDF chunks. Every equation, Algorithm 1, every table and every figure was compared with the rendered page. Three machine checks were run: (1) every numeric table row of the note was matched as a contiguous run against the text extraction; (2) for Tables 1, 15, 16, 17, 21 and 22 the method label and bit group in front of each matched run were compared with the note's row labels (Tables 5 and 6 by eye); (3) every Avg. and C.S Avg. cell of Tables 1, 2, 5, 6, 7, 8, 16, 17, 18, 21 and 22 was recomputed from its row. The 24 Fig. 7 cell values exist only as drawn glyphs (no text layer). They were re-read from the render; their row means reproduce all 16 entries of Table 4 to within 0.1 (15 round to the printed value exactly; Phi3.5 / Ours / C4 gives 93.93 against 94.0). As a second check the four heatmap rasters and the colour bar were extracted from `ptq/inbox/pdf/Colla-Q.pdf` and each cell colour was mapped through the colour bar: 23 of the 24 values come back within 0.3 of the digits read and the last within 0.6, which is the resolution of the colour scale. The eight bit labels of Fig. 1b and the tick labels of Fig. 4 were also read, with their positions, from the figures' own text layers; both agree with the note.

**Claims checked.** About 320 itemised claims, counting each table row once. They cover about 800 numeric table cells, all 12 equations and the 14 steps of Algorithm 1 (symbol by symbol), all page / table / figure / equation references, every derived number in the bullets (differences, win counts, means), the setup statements (models, bit-widths, calibration sets and sizes, baselines), and the statements of what the authors claim. In addition, 24 statements about other project notes were spot-checked by search inside those notes; all matched.

**Outcome.** No transcription error was found in any equation, algorithm step, table cell, Fig. 7 value or page reference. The note's own derivations (Eq. 2 conditions, the ANOVA identity for ρ, the textbook-model equivalence, the greedy optimality argument, the budget arithmetic) were re-derived and hold. The errors were in a few derived statements, in criticisms that the paper's own tables or text answer, and in the section on other project notes, which had gone stale.

**Corrections** (14)

| # | Location in the note | What the note said | What the paper (or source) says | Page |
|---|---|---|---|---|
| 1 | Limitations, baselines bullet | BSP / OA-GPTQ jump about 27 points from zero-shot to 5-shot MMLU "where every other row differs by 3 to 5" | Only FP16 and the other 2.54-bit rows fall in that range (+2.8 to +4.8). The 2.05- and 1.57-bit rows change by +7.9, +3.0, +0.3, +0.6, +1.1 and -2.5 | Tables 1, 15; pp.6, 14 |
| 2 | Claims list, expert-level allocation | Listed as a claim the tables do not support | Supported on both averages: +0.7 / +2.2 / +2.6 on Table 8's Avg., +0.1 / +0.9 / +2.7 on the eight-task mean. Reworded as supported but thin at 2.54 bits | Tables 8, 22; pp.8, 17 |
| 3 | Claims list, combined objective | Listed as unsupported, with the gain "largest at 2.05 bits" | Both averages improve at every budget. The gain is largest at 1.57 bits on the eight-task mean and on C.S Avg.; it is largest at 2.05 bits only on Table 7's own Avg. Reworded as supported in part | Tables 7, 21; pp.8, 17 |
| 4 | Claims list, metric comparison | "false under PMQ's ILP", set against the p.7 sentence | The p.7 sentence is about Table 5 (minimax), where it holds. The reversal under ILP is in Table 19, which the appendix prints without stating it | pp.7, 16 |
| 5 | Internal inconsistencies, p.6 against p.14 | The paper "does not spell out" that C4 is for allocation and WikiText2 for GPTQ | p.5 says the allocation is determined on the C4 sample and p.6 names WikiText2 as the GPTQ calibration set. Loose wording on p.14, not a contradiction. The setup bullet was aligned | pp.5, 6, 14 |
| 6 | Core problem, claimed outcome | The abstract claims "higher accuracy than routing-based allocation" | The abstract claims improved overall MoE performance and reduced calibration dependence and names no baseline | p.1 |
| 7 | Ablations, first bullet | "Neither component helps alone" | Minimax with PMQ's metric is +0.2 at 2.54 bits. Softened to "not reliably" | Table 19, p.16 |
| 8 | Limitations, evaluation bullet | "Accuracy-only evaluation on multiple-choice tasks" | Table 18 also uses Lambada_mul_fr word prediction, and BoolQ is yes/no | pp.5, 16 |
| 9 | Relation to other work, opening | No note exists for PMQ, MxMoE or QuantMoE-Bench; Colla-Q is the first MoE-specific method in the notes | `MC-MoE.md` (the PMQ paper), `MCSharp.md`, `MoEQuant.md` and `EAQuant.md` are in `ptq/papers/` | project files |
| 10 | Setup, PMQ provenance; Table 18 discussion | Left open whether PMQ rows are copied or rerun; treated all four Table 18 mismatches alike | The paper is indeed silent. Cross-check: the Mixtral PMQ rows of Tables 1 and 15 equal the PMQ paper's printed values to rounding (30 cells), so the PMQ BoolQ mismatch (73.6 against 67.8) is published against reproduced | pp.6, 14, 16; `MC-MoE.txt` |
| 11 | Limitations, MMLU bullet | The MMLU lead "roughly halves" under 5-shot | True at 2.54 and 2.05 bits (+3.0 to +1.3, +6.1 to +3.4). At 1.57 bits it falls from +4.3 to +0.7 | Tables 1, 15 |
| 12 | Algorithm notes | Mixtral budgets "are therefore 20, 16 and 12 bits" | The paper states no budget. Kept as an inference, hedged, and corroborated by the PMQ allocation maps recorded in `MC-MoE.md` | p.5 |
| 13 | Setup (models), Core problem | "64+2 means 64 routed plus 2 shared experts" and HAWQ "is not about MoE", stated as facts | Neither is in the PDF. Now tagged as a reading and as from memory | pp.10, 14 |
| 14 | Ablations, error-only bullet | Error-only minimax "uses neither ρ nor any routing statistic" | No explicit routing statistic. Eq. 10 does not say whether the error is summed over routed tokens, which is the note's own open question 1 | p.5 |

**Added** (11 groups)

- Provenance of the PMQ numbers (Experimental setup, Results, Limitations, Relation, Reproducibility). The Mixtral PMQ rows are the PMQ paper's published values. This paper's FP16 row differs from that paper's 16-bit row by -1.6 to +2.5 points per task, so the Mixtral comparison with PMQ crosses evaluation pipelines. Measured against each pipeline's own FP16 mean the gaps become +0.7, +0.4 and about -0.25.
- BSP at 2.54 bits on Mixtral: 5-shot MMLU 51.7 here against 31.57 in the PMQ paper's reproduction; eight-task average 44.0 against 49.07.
- Table 2's own Avg. gaps for DeepSeek and Phi3.5; PMQ's DeepSeek BoolQ above FP16; OA-GPTQ's DeepSeek MMLU within 0.1 of Colla-Q's; Mixtral MathQA -2.7 at 2.54 bits.
- The full set of zero-shot to 5-shot MMLU changes at 2.05 and 1.57 bits.
- The Fig. 1 caption claim that strong experts degrade less at low bit-widths (no number backs it); the unlabelled Size (GB) line in Fig. 1a; the PMQ paper's model sizes for the three budgets.
- Granularity ablation: Table 8's own Avg. differences, the MMLU-only differences and the 4-to-4 task split at 2.54 bits.
- Table 18: Colla-Q's own matched-calibration pattern (best cell matched in four of six columns); the Phi3.5 asymmetry (PMQ's C4 row repeats Table 17, Colla-Q's does not); the Mixtral Colla-Q C4 average at the edge of rounding.
- PMQ's actual integer program next to this paper's Eq. 8, and the equality-budget remark on the Table 20 reading.
- Paper-side statements that temper three criticisms: the MxMoE comparison is called fair (pp.13-14); the authors themselves limit the speedup to expert kernels (p.9); the body says "most" bit-width settings (p.6).
- The one-sided critical value for the Spearman correlations; the "as well" wording on per-channel GPTQ; the p.5 sentence that fixes the C4 / WikiText2 split.
- Four project notes in the relation section: `MC-MoE.md`, `MCSharp.md`, `MoEQuant.md`, `EAQuant.md`.

**Not verified, and why**

- Plotted values in Figs. 1a, 1b, 3, 4, 5 and 6: nothing is printed. The out-of-order tick labels on Fig. 4's right axis (100, 90, 70, 80, 60) were confirmed on the rendered page and from the label positions in the figure's own text layer (five evenly spaced ticks with the labels 70 and 80 in each other's place); what that implies for the plotted TFLOPS points cannot be determined.
- Everything tagged [FROM MEMORY] (Breiman's bound, chance levels, Mixtral layer dimensions, top-2 renormalisation, Spearman critical values, HAWQ's scope): not checkable against local sources. They agree with my own recollection and none contradicts the PDF. The Mixtral budget arithmetic that depends on the dimensions is corroborated independently by `MC-MoE.md`.
- Which BSP and OA-GPTQ cells are copied from Li et al. 2024 and which are reproduced, and how faithful the MxMoE rows are: QuantMoE-Bench and MxMoE are not available locally.
- Whether the DeepSeek and Phi3.5 PMQ rows are faithful reproductions: no published reference exists for them.
- The PMQ paper's numbers were checked in its text extraction (`ptq/inbox/text/MC-MoE.txt`) and in `MC-MoE.md`, not on its rendered PDF. That the Mixtral rows were copied, not re-obtained, is an inference from 30 matching cells next to non-matching FP16 and uniform rows; the paper does not say.
- The three Colla-Q mismatches between Table 18's C4 rows and Tables 1 and 17 (0.7, 2.0 and 6.0 points) remain unexplained.
- Statements about other project notes were spot-checked by search in those notes, not against those notes' own PDFs.
- The code repository was not opened.

**Ledger.** `ptq/research_notes/ledger/Colla-Q.csv` parses as two rows of eight fields in the column layout of `AWQ.csv` and agrees with the read coverage above. It was left unchanged.
