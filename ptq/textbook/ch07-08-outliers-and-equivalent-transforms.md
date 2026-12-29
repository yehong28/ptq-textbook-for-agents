# Chapters 7-8. Outliers and Equivalent Transformations

Status: first full draft, written from the paper notes only. No source PDF was re-verified while writing. Every number carries its source as [Note, Table/Figure/page]. Flags from the notes ([FROM MEMORY], extraction caveats, ambiguous cells) are carried over. Statements labelled "my derivation" or "my inference" are not in any note.

Notation used throughout. Weights $W\in\mathbb{R}^{d_{out}\times d_{in}}$, calibration inputs $X\in\mathbb{R}^{d_{in}\times n}$ (one column per token), layer output $WX$, proxy Hessian $H=XX^\top$, quantizer $Q$ with step $\Delta$ and $b$ bits, $\hat W=Q(W)$, $E=W-\hat W$, layer objective $\|WX-\hat WX\|_F^2=\mathrm{tr}(EHE^\top)$. An *input channel* $j$ is row $j$ of $X$ and column $j$ of $W$. A *token* $t$ is column $t$ of $X$. Chapter-specific symbols:

| Symbol | Meaning | Paper symbols it replaces |
|---|---|---|
| $a_j=\max_t\lvert X_{jt}\rvert$ | calibration max of input channel $j$ | $\max(\lvert X_j\rvert)$ (SmoothQuant) |
| $w_j=\max_i\lvert W_{ij}\rvert$ | max of weight column $j$ | $\max(\lvert W_j\rvert)$ (SmoothQuant) |
| $s\in\mathbb{R}^{d_{in}}_{>0}$, $D=\mathrm{diag}(s)$ | per-input-channel scale | $s$ (SmoothQuant, OS+, OmniQuant, AWQ) |
| $c\in\mathbb{R}^{d_{in}}$ | per-input-channel shift | $z$ (OS+), $\delta$ (OmniQuant) |
| $\alpha$ | migration strength | $\alpha$ (SmoothQuant, AWQ) |
| $\theta$ | outlier magnitude threshold | $\alpha=6.0$ (LLM.int8), $t$ (OS+) |
| $\tau$ | SpQR error-reduction threshold | $\tau$ |
| $g_1,g_2$ | SpQR weight group / statistics group size | $\beta_1,\beta_2$ |
| $r_o$ | fraction of weights stored as outliers | $r_o$ (SpQR), $\alpha$ (AdpQ) |
| $\lambda$ | MagR $\ell_\infty$ penalty | $\alpha$ (MagR) |
| $\rho$ | MagR step-shrink factor | $\beta$ (MagR) |
| $\gamma,\beta\in[0,1]$ | learnable clipping strengths | $\gamma,\beta$ (OmniQuant LWC, PrefixQuant) |
| $\mathcal{S}$ | set of sink / pivot / outlier token positions | $S$ (KVSink), $p$ (IntactKV) |

Scope boundary. Orthogonal (rotation) transforms, QuIP/QuaRot/SpinQuant/DuQuant, belong to the rotation chapter. They appear here only where a note states something about the diagonal methods of this chapter.

---

## 1. Motivation and the fundamental problem

A uniform quantizer spends its $2^b$ levels evenly over a range. If one coordinate of a tensor is a hundred times larger than the rest and shares their range, the rest get a hundredth of the levels. The whole chapter is variations on what "shares their range" means and how to stop the sharing without paying for it at inference.

Three empirical facts set the problem.

1. **Activations, not weights, are the hard part at 8 bits.** Naive W8A8 with per-tensor activation ranges collapses on OPT-175B: average accuracy 35.5 against 66.9 for FP16, WikiText perplexity 93080 against 10.99 [SmoothQuant, Table 3, p.6]. Activation outliers are about $100\times$ typical values [SmoothQuant, Sec. 3, p.3]; LLM.int8 reports up to $20\times$ other dimensions with non-outlier dimensions mostly in $[-3.5,3.5]$ [LLM-int8, p.2; Table 4 caption, p.17].
2. **The large values sit in a few fixed input channels.** At 6.7B parameters and sequence length 2048 there are about 150k outlier entries per sequence concentrated in 6 hidden dimensions [LLM-int8, p.8]. Zeroing those dimensions drops mean top-1 probability from about 40% to about 20% and raises validation perplexity by 600-1000%; zeroing 7 random dimensions changes perplexity by 0.1% [LLM-int8, p.8]. So the outliers cannot be clipped away.
3. **The kernel cannot express the obvious fix.** Per-channel activation quantization is nearly lossless in simulation (OPT-175B average 71.4 against 71.6 FP16, where per-tensor gives 32.3 and per-token 31.7) [SmoothQuant, Table 1, p.3], but an integer GEMM can only factor a scale out along the dimensions that are *not* summed over. The input-channel index is the summed one (Section 2.2).

A second, later set of facts complicates the picture.

4. **There is a different outlier that is fixed in token position, not in channel.** At [BOS] and a few early low-semantic tokens the residual stream carries values above $10^3$, "hundreds of times larger" than channel outliers [IntactKV, Sec. 2.2, p.3]. In Llama-2-7B, 2 of 2048 tokens account for 51.7 of 54.6 total MSE (94.7%) under 4-bit per-token dynamic quantization at the output of block 2 [PrefixQuant, Figure 1, p.1].
5. **Weight outliers are not the activation outliers seen from the other side.** Weight sensitivity under the layer objective is only partly column-structured; SpQR finds row, column, attention-head, rotary-period and unstructured patterns in LLaMA-65B [SpQR, Sec. 3.2, pp.4-5], and OWQ finds that the sensitive columns are in general not the large-magnitude columns [OWQ, Fig. 3, p.4].
6. **The severity is model-dependent and may be shrinking.** A replication on six models finds only OPT-6.7B degraded by naive W8A8; the authors attribute outliers to training choices, not scale [CalibrationOutliers, Sec. 4.4, p.6; p.8]. That paper reports no numbers, only charts [CalibrationOutliers, Read coverage].

The methods of this chapter are the possible responses to "a few coordinates need a different range":

| Response | Mechanism | Methods |
|---|---|---|
| Give them their own precision | partition the matmul sum; outlier part in FP16/INT8 | LLM.int8, Atom, OWQ, SpQR, AdpQ |
| Re-express the layer so the range is shared fairly | function-preserving diagonal/affine reparameterisation | SmoothQuant, OS+, OmniQuant LET, AWQ |
| Shrink the range without changing the function much | move $W$ inside the near-kernel of $X$, or clip | MagR, LWC, percentile/token-wise clipping |
| Remove the outliers from the tensor being quantized | put them in a fixed full-precision prefix | IntactKV, PrefixQuant, KVSink, sink-aware KVQuant |

The argument of the chapter is that these four are answers to different outlier populations (channel, token, weight-sensitivity), that no single one covers all three, and that the published evidence for each is confounded with quantizer granularity far more often than the papers acknowledge.

---

## 2. Mathematics from first principles

### 2.1 What an outlier costs: effective levels

Take a symmetric max-abs quantizer on a tensor with global maximum $m$: $\Delta=m/(2^{b-1}-1)$ [SmoothQuant, Eq. 1, p.2]. A channel whose own maximum is $m_j$ occupies $m_j/\Delta$ levels on each side, so its effective number of levels is

$$L_j \approx 2^{b}\,\frac{m_j}{m}$$

[SmoothQuant, Sec. 3, p.3; FPTQ-verified, Sec. 3.3.1, p.4]. With $b=8$ and $m/m_j=100$ that is 2-3 levels [SmoothQuant, p.3].

Under the usual uniform-noise model (rounding error uniform on $[-\Delta/2,\Delta/2]$, variance $\Delta^2/12$), the per-channel signal-to-noise ratio is $\mathbb{E}[X_{jt}^2]\cdot 12/\Delta^2$, which falls as $(m_j/m)^2$ and by a factor 4 per bit removed. (My derivation; the notes state only the level count.) Two consequences follow that the notes support empirically:

- The problem gets worse quickly as $b$ falls. At 4 bits, a magnitude ratio of 461 between an outlier token and the median token leaves $15/461$ of a level for the median token, so it rounds to zero [PrefixQuant, Mathematics section, the note-writer's derivation from Eq. 1-2 using the ratio on p.5].
- When the range is set by outliers the error is *range-dominated* and nearly independent of $b$. Static per-token Key quantization with sink tokens in the calibration statistics gives MSE$\times100$ of 86.73 / 89.60 / 107.36 at 4 / 3 / 2 bits; with sinks excluded, 16.39 / 20.41 / 46.14 [KVSink, Table 1, p.6].

### 2.2 Why the scale cannot be per input channel

Entry $(i,t)$ of the output is $Y_{it}=\sum_j W_{ij}X_{jt}$. An integer kernel computes $\sum_j \bar W_{ij}\bar X_{jt}$ with integer $\bar W,\bar X$. For this to equal $Y_{it}$ up to a scalar, the scalar has to come out of the sum over $j$:

$$Y_{it}\approx \Delta^W_i\,\Delta^X_t\sum_j \bar W_{ij}\bar X_{jt},\qquad \bar W_{ij}=\Big\lfloor \tfrac{W_{ij}}{\Delta^W_i}\Big\rceil,\ \ \bar X_{jt}=\Big\lfloor \tfrac{X_{jt}}{\Delta^X_t}\Big\rceil .$$

So $\Delta^W$ may vary per output channel $i$ and $\Delta^X$ per token $t$, and neither may depend on $j$ [SmoothQuant, Eq. 2, p.3; LLM-int8, Eq. 7 and Sec. 4.3, pp.4, 9]. LLM.int8's "vector-wise quantization" is exactly this outer-product denormalisation, $C\approx (c_x\otimes c_w)^{-1}\,(X_{i8}W_{i8})$ [LLM-int8, Eq. 7, p.4].

Per-token ranges therefore do nothing for a channel outlier: the outlier channel is present in every token, so every token's range is set by it. This is the content of the INT8 per-token row of [SmoothQuant, Table 1, p.3] and of the failure of ZeroQuant on OPT-175B [SmoothQuant, Table 3, p.6].

Group-wise scales are the escape that costs kernel work. With contiguous groups $G$ of input channels, $Y\approx\sum_{G} \Delta^X_{G}\Delta^W_{G}(\bar X_G\bar W_G^\top)$; each partial product is integer but the partial sums must be accumulated in floating point because the scales differ [Atom-verified, Sec. 4.2, p.6].

### 2.3 The group of function-preserving reparameterisations

For any invertible $A\in\mathbb{R}^{d_{in}\times d_{in}}$ and shift $c$,

$$WX+b\mathbf{1}^\top=(WA)\,\big(A^{-1}(X-c\mathbf{1}^\top)\big)+(b+Wc)\mathbf{1}^\top .$$

Derivation: $(WA)A^{-1}(X-c\mathbf{1}^\top)=WX-Wc\mathbf{1}^\top$, and adding $(b+Wc)\mathbf{1}^\top$ restores $WX+b\mathbf{1}^\top$ [OutlierSuppressionPlus-Corrected, Eq. 3-4, p.4; OmniQuant, Eq. 3, p.6]. This is an identity in full precision. It changes the quantization problem because $Q$ does not commute with $A$: we now quantize $\tilde W=WA$ and $\tilde X=A^{-1}(X-c\mathbf{1}^\top)$.

The transform is free at inference only if $A^{-1}$ and $c$ can be absorbed into whatever produced $X$. That restricts $A$:

- $A=D$ diagonal: absorbable into a preceding LayerNorm ($\tilde\gamma=\gamma\oslash s$, $\tilde\beta=(\beta-c)\oslash s$) or the output rows of a preceding linear layer [OutlierSuppressionPlus-Corrected, p.4; SmoothQuant, p.4]. This chapter.
- $A$ a permutation: absorbable by reindexing [Atom-verified, Sec. 4.1, p.5].
- $A$ orthogonal: passes through RMSNorm but not through element-wise nonlinearities; needs online transforms at some sites. Rotation chapter.

Three structural limits of the diagonal case follow directly:

1. **A nonlinearity between producer and consumer blocks absorption.** OmniQuant applies no learnable transform at the second FFN linear layer [OmniQuant, p.6, p.15]; SmoothQuant by default smooths only the inputs of self-attention and FFN layers [SmoothQuant, pp.4-5].
2. **The shift needs a bias.** $Wc$ has to go somewhere; a bias-free model has no free slot. OS+ therefore switches shifting off for LLaMA [OutlierSuppressionPlus-Corrected, App. C.1, p.17].
3. **A residual stream consumed at several sites needs one $s$ for all consumers, or an extra op.** For Post-LN BERT the identity branch must become a channel-wise multiply-add [OutlierSuppressionPlus-Corrected, p.4, Fig. 2b]. For q/k/v sharing one input, one $s$ serves three weight matrices [OutlierSuppressionPlus-Corrected, Eq. 7, p.5; OmniQuant, p.15].

Inside attention there is a second free diagonal: $\mathrm{Softmax}(QK^\top)=\mathrm{Softmax}\big((Q\oslash s_a)(s_a\odot K)^\top\big)$, absorbed into the query and key projection weights [OmniQuant, Eq. 5, p.6]. QServe uses the one-sided version, scaling keys down and queries up, when only keys are quantized, noting no migration-strength search is needed [QServe, grep-level reading, lines on Fig. 7 and the fused $W_Q\leftarrow\Lambda W_Q$, $W_K\leftarrow\Lambda^{-1}W_K$].

### 2.4 What a diagonal transform does to the layer objective

Weight-only case first. Quantize $\tilde W=WD$, keep activations exact. The output error is $(\tilde W-Q(\tilde W))D^{-1}X$, so with $\tilde E=\tilde W-Q(\tilde W)$,

$$\|WX-Q(WD)D^{-1}X\|_F^2=\mathrm{tr}\big(\tilde E\,D^{-1}HD^{-1}\,\tilde E^\top\big).$$

(My derivation; it is the AWQ objective [AWQ, Eq. 4, p.5] rewritten in the chapter's notation.) A diagonal transform replaces the Hessian $H$ by $D^{-1}HD^{-1}$, with diagonal $H_{jj}/s_j^2$. Choosing $s_j\propto\sqrt{H_{jj}}$ would make the transformed Hessian a correlation matrix with unit diagonal, i.e. every input channel equally "loud". The price is in $\tilde E$: scaling column $j$ of $W$ up by $s_j$ can raise the group maximum and hence $\Delta$ for every other weight sharing its range. AWQ's elementwise version of this trade is

$$\frac{\mathrm{Err}\big(Q(ws)\,x/s\big)}{\mathrm{Err}\big(Q(w)\,x\big)}=\frac{\Delta'}{\Delta}\cdot\frac1s$$

under the assumptions that the rounding error is distribution-invariant to $s$ and $\Delta'\approx\Delta$ [AWQ, Eq. 3, p.4]. AWQ searches $s=s_X^{\alpha}$ with $s_X$ the per-channel mean magnitude and $\alpha\in[0,1]$ on a grid of 20 [AWQ, Eq. 5 and Sec. 5.1].

Reading the diagonal of the quadratic form the other way gives OWQ's column sensitivity. $\mathrm{tr}(EHE^\top)=\sum_{j,k}H_{jk}\langle E_{:,j},E_{:,k}\rangle$; keeping only $j=k$,

$$\text{sensitivity}_j=H_{jj}\,\|E_{:,j}\|_2^2$$

[OWQ, Eq. 6, p.4; the note's derivation of the diagonal reading]. So AWQ and OWQ act on the same quantity. AWQ divides $H_{jj}$ down by rescaling; OWQ zeroes $E_{:,j}$ for the top-$k$ columns by leaving them in FP16. (My synthesis.)

Weight-and-activation case. To first order the output error is $E_{\tilde W}\tilde X+\tilde W E_{\tilde X}$. Both terms depend on $s$ through two ranges and two norms, and the terms are coupled through the product $Q(\tilde X)Q(\tilde W)$. OS+ writes the exact objective for one linear layer:

$$\min_s\ \mathbb{E}\Big\|Q\big(W D\big)\,Q\big(D^{-1}(X-c\mathbf{1}^\top)\big)+\tilde b\mathbf{1}^\top-(WX+b\mathbf{1}^\top)\Big\|_F^2$$

[OutlierSuppressionPlus-Corrected, Eq. 6, p.5], and for attention takes the loss at the attention output with one shared $s$ for q/k/v rather than summing three linear losses [OutlierSuppressionPlus-Corrected, Eq. 7, p.5].

### 2.5 SmoothQuant's rule, and the sense in which $\alpha=\tfrac12$ is optimal

SmoothQuant sets

$$s_j=\frac{a_j^{\alpha}}{w_j^{1-\alpha}}$$

[SmoothQuant, Eq. 4, p.4]. After the transform the per-channel maxima are $\max_t|\tilde X_{jt}|=a_j/s_j=(a_jw_j)^{1-\alpha}$ and $\max_i|\tilde W_{ij}|=s_jw_j=(a_jw_j)^{\alpha}$; at $\alpha=\tfrac12$ both equal $\sqrt{a_jw_j}$ for every $j$ [SmoothQuant, note's algebra from Eq. 4, consistent with p.4].

A cleaner statement of what this achieves (my derivation, not in the notes). Let $R_X(s)=\max_j a_j/s_j$ and $R_W(s)=\max_j s_jw_j$ be the per-tensor activation and weight ranges. For any $s$ and any $j$,

$$R_X(s)\,R_W(s)\ \ge\ \frac{a_j}{s_j}\cdot s_jw_j=a_jw_j\quad\Longrightarrow\quad R_X R_W\ge\max_j a_jw_j,$$

For positive $a_j,w_j$, every $\alpha\in[0,1]$ in Eq. 4 attains equality. Put $M=\max_j a_jw_j$. Then $R_X=M^{1-\alpha}$ and $R_W=M^\alpha$. The choice $\alpha=\tfrac12$ additionally equalizes the two per-channel maxima, and hence the two tensor maxima. Floors for zero channels and clipping can change this calculation. That is a statement about ranges, not about output error, and the gap between the two is exactly OS+'s criticism: SmoothQuant gives the smallest activation MSE (3.65) and a weight MSE of 0.43, yet an output MSE of 3535.86, where OS+ scaling has activation MSE 48.54, weight MSE 0.02 and output MSE 1334.89 [OutlierSuppressionPlus-Corrected, Table 6, p.9; model and layer not identified in the paper per the note].

The rule also says nothing about which weight granularity is in use. With per-output-channel weight ranges, scaling column $j$ of $W$ changes the range of every row, so more migration is tolerable than with per-tensor weights. The note conjectures this is why the later-added LLaMA-family results need $\alpha$ of 0.6-0.9 with per-channel weights while OPT/BLOOM use 0.5 with per-tensor weights [SmoothQuant, Tables 6-7, p.7; Limitations, flagged there as the note-writer's conjecture].

### 2.6 Shifting: asymmetry across channels

Channel outliers are one-sided, and different channels sit on different sides. In OPT-66B, channel 8725 occupies $(-97,-58)$ and channel 6354 occupies $(5.7,43)$; each has width about 40 but the tensor range is about 140 [OutlierSuppressionPlus-Corrected, Fig. 1a, pp.2-3]. One-sidedness is also why zero-point (asymmetric) quantization beats absmax before decomposition and why that advantage disappears once the outlier channels are split off [LLM-int8, Table 1, p.6; Sec. 4.3, p.9]: of 6-7 outlier dimensions at 6.7B-13B, 6 are one-sided [LLM-int8, Table 4, p.17].

A per-tensor zero-point can centre one interval; it cannot centre several channels on different sides. A per-channel shift can:

$$c_j=\tfrac12\big(\max_t X_{jt}+\min_t X_{jt}\big)$$

[OutlierSuppressionPlus-Corrected, Eq. 5, p.5], after which the tensor range equals the widest single-channel range (140 to 40 in the example). The shift costs nothing in the weights; it only changes the bias to $b+Wc$.

### 2.7 Reducing the search: thresholds, and learning

A free $s\in\mathbb{R}^{d_{in}}$ under a non-differentiable objective is hard to optimise. Three reductions are in the notes.

- One scalar exponent: $s=s(\alpha)$ [SmoothQuant, Eq. 4; AWQ, Eq. 5].
- One scalar threshold: $s_j=\max\big(1,\ \max_t(X_{jt}-c_j)/\theta\big)$ [OutlierSuppressionPlus-Corrected, Eq. 8, p.6]. Channels below $\theta$ are untouched, channels above are squeezed into $(-\theta,\theta)$; $s_j\ge1$ always.
- Gradient descent on $s$, $c$, $s_a$ and clipping strengths against a block-output loss, with straight-through rounding implied [OmniQuant, Eq. 1-5; the STE statement is flagged [FROM MEMORY] in the note].

OmniQuant's clipping is parameterised relative to the current min/max:

$$\Delta=\frac{\gamma\max(\tilde W)-\beta\min(\tilde W)}{2^b-1},\qquad z=-\Big\lfloor\frac{\beta\min(\tilde W)}{\Delta}\Big\rceil,\qquad \gamma,\beta\in[0,1]$$

[OmniQuant, Eq. 2, p.5]. The relative form matters because the equivalent transform changes $\tilde W=WD$ at every step, so an absolute threshold (PACT) or absolute step (LSQ) goes stale [OmniQuant, Sec. A6, p.20; Table A14].

### 2.8 Mixed-precision decomposition

Matmul is a sum over $j$, so any partition of the input channels is exact:

$$WX=\sum_{j\in O}W_{:,j}X_{j,:}+\sum_{j\notin O}W_{:,j}X_{j,:}$$

[LLM-int8, Eq. 8, p.5]. Put the first sum in FP16 and the second in INT8 and the outlier channels no longer set the INT8 range. LLM.int8 chooses $O$ per input at run time as the channels with any entry above $\theta=6.0$; $|O|\le7$ up to 13B, about 0.1% extra memory [LLM-int8, p.5]. Atom fixes $O$ offline as the 128 channels with largest $\sum_t X_{jt}^2$, permutes them to the end and runs that block in INT8 [Atom-verified, Sec. 4.1 and 5.1]. OWQ fixes $O$ as the top-$k$ columns by $H_{jj}\|E_{:,j}\|^2$ and keeps them in FP16 for a weight-only format [OWQ, Eq. 6].

Note that Atom's selection statistic $\sum_tX_{jt}^2$ is $H_{jj}$. OWQ's ablation says $H_{jj}$ alone is nearly as good as the full score (OPT-6.7B 11.25 against 11.23; LLaMA-7B 6.76 against 6.64 WikiText-2 perplexity) while weight-error alone and weight-magnitude alone are far worse [OWQ, Table 7, p.8]. So the activation-side and weight-side "outlier column" criteria coincide to a good approximation. (The identification of Atom's statistic with $H_{jj}$ is my observation.)

### 2.9 Sensitivity of a single weight

For an unstructured outlier format one needs a per-weight score. SpQR defines the sensitivity of $W_{ij}$ as the smallest achievable output error when that entry is forced to its quantized value and all other entries of the row are free:

$$s_{ij}=\min_{W'}\|WX-W'X\|_F^2\ \ \text{s.t.}\ \ W'_{ij}=Q(W_{ij})$$

[SpQR, Eq. 1, p.4]. The objective separates over rows. For row $i$ let $\delta=W'_{i,:}-W_{i,:}$ and $\kappa=Q(W_{ij})-W_{ij}$. Writing $\delta$ as a column, minimise the half-loss $\tfrac12\delta^\top H\delta$ subject to $e_j^\top\delta=\kappa$: stationarity gives $\delta=-\mu H^{-1}e_j$, the constraint gives $\mu=-\kappa/[H^{-1}]_{jj}$, and

$$\delta^\star=\frac{\kappa}{[H^{-1}]_{jj}}H^{-1}e_j,\qquad s_{ij}=\frac{(W_{ij}-Q(W_{ij}))^2}{[H^{-1}]_{jj}}$$

This $s_{ij}$ is the full squared error defined above for $H=XX^\top$. The half-loss gives $s_{ij}/2$. Keep this factor when comparing absolute thresholds. [SpQR, Eqs. 1–2 p.4. The local extraction loses denominator detail, so the full-loss convention here follows the derivation.]

Relation to OWQ (my derivation, standard Schur-complement fact). $1/[H^{-1}]_{jj}=H_{jj}-H_{j,\bar\jmath}H_{\bar\jmath\bar\jmath}^{-1}H_{\bar\jmath,j}\le H_{jj}$. So SpQR's score is OWQ's diagonal score per weight, discounted by the part of channel $j$'s input that the other channels can reproduce. A channel that is large but linearly predictable from others is "weak" for OWQ and cheap for SpQR. SpQR further evaluates the score dynamically inside the GPTQ sweep on the already-compensated weight, using the inverse-Hessian sub-block GPTQ has anyway [SpQR, Sec. 3.1, p.4].

### 2.10 Bit accounting for outlier formats

Outlier formats are compared at "average bits", and the conventions differ.

- SpQR: $\bar b\simeq b_w+\dfrac{b_s+b_z}{g_1}+\dfrac{64}{g_1g_2}+32\,r_o$. Each outlier costs about 32 bits (16-bit value plus 16-bit column index). With $b_w=b_s=b_z=3$, $g_1=16$, $g_2=32$, $r_o=0.4\%$: about 3.63 bits [SpQR, Eq. 4 and worked example, pp.18-19].
- OWQ uses $t=w+\tfrac{16-w}{12}r$ when $rd^2$ of the $12d^2$ weights of an OPT block are FP16 [OWQ, App. D.2]. For $d=4096$ and a 3.01-bit target, the released all-layer policy protects six columns in each attention projection (0.146% of its columns), two in fc1 and six in fc2 [owq/main.py:70–86, model_config.json:2–4].
- AdpQ: $b_{avg}=\big(b_C+\tfrac{32}{g}\big)(1-r_o)+\big(b_O+\log_2g+\tfrac{32}{g}\big)r_o$; at $g=128$ every 1% of outliers adds about 0.07-0.08 bits [AdpQ, Eq. 14, p.7 and the note's check].
- Atom: $\dfrac{(4096-128)\cdot4+128\cdot8}{4096}+\dfrac{16}{128}=4.25$ for a nominal "W4A4" [Atom-verified, footnote 1, p.6].

### 2.11 Shrinking the range inside the near-kernel: MagR

If $X$ is rank-deficient, any $W+N$ with $NX=0$ has the same output, and one can choose the member with smallest per-row $\ell_\infty$ norm. MagR solves, per output channel $w$ (a row of $W$ in our convention; a column in the paper's),

$$\min_{w}\ \tfrac12\|X^\top w-X^\top\hat w\|^2+\lambda\|w\|_\infty$$

by proximal gradient, with $\mathrm{prox}_{t\|\cdot\|_\infty}(v)=v-t\,\mathrm{proj}_{\|\cdot\|_1\le1}(v/t)$ from Moreau decomposition (the conjugate of $\|\cdot\|_\infty$ is the indicator of the unit $\ell_1$ ball) [MagR, Eq. 2-4, pp.5-6; the conjugate step is the note-writer's filling-in]. Motivation: with a min/max step and no clipping, $\|X^\top(Q(w)-w)\|\le\sigma_{\max}(X)\sqrt{d_{in}}\,\Delta/2$ and $\Delta\propto$ range $\le2\|w\|_\infty$ [MagR, p.4]. The price is an output drift bounded by $\sqrt{2\lambda\|\hat w\|_\infty}$ [MagR, p.5].

MagR is this chapter's only method that is *not* an equivalent transform: it changes the function slightly (Llama-2-7B perplexity 5.47 to 5.52 with no quantization at all [MagR, Table 1, p.4]) and in exchange needs no inverse at inference.

### 2.12 The data-free limit: AdpQ

AdpQ starts from $\min_{\hat W}\|WX-\hat WX\|^2+\lambda\sum_i|\hat w_i/w_i|$ and assumes $H=bI$. The solution is the soft threshold $\hat w_i=\mathrm{sign}(w_i)\,\mathrm{ReLU}(|w_i|-\lambda'/|w_i|)$ with $\lambda'=\lambda/2b$ [AdpQ, Eq. 1-4, pp.3-4]. Since $\hat w_i\ne0\iff w_i^2>\lambda'$, selecting the top $r_o$ fraction of non-zeros is magnitude thresholding [AdpQ, flagged in the note as the reader's inference, not stated in the paper]. Setting $H\propto I$ removes exactly the anisotropy that Sections 2.4-2.9 exploit.

### 2.13 Token outliers and attention

Per-token dynamic ranges isolate a token outlier from the other tokens but still quantize the outlier token coarsely, and the outlier token is the one everything attends to. Two formal statements are available.

**A perturbation bound.** For one head, $h=\mathrm{softmax}(qK^\top/\sqrt d)\,VW^O$ with $n$ cached tokens,

$$\|\Delta h\|_2\le C_1\|\Delta K\|_{2,\infty}\|\Delta V\|_F+C_2\|\Delta K\|_{2,\infty}+C_3\|\Delta V\|_F,$$

$C_1=\tfrac{n^{3/2}}{\sqrt d}C_3\|q\|_2$, $C_2=C_1\|V\|_2$, $C_3=\|W^O\|_2$ [IntactKV, Theorem 1, p.5]. Proof sketch: split $\Delta h=[\Delta s\,(V+\Delta V)+s\,\Delta V]W^O$, bound $\|\Delta s\|_\infty\le\tfrac{n}{\sqrt d}\|q\|_2\|\Delta K\|_{2,\infty}$ from the softmax condition number $\kappa(x)=n\|x\|_\infty$, and use $\|\Delta s\|_2\le\sqrt n\|\Delta s\|_\infty$ [IntactKV, App. A, p.12]. Keeping the pivot rows exact sets $\Delta K_{\mathcal S}=\Delta V_{\mathcal S}=0$. Caveats recorded in the note: the $K$ term is a max over rows, so it shrinks only if a pivot row was the argmax; $q$ is treated as unperturbed; the bound is single-head, single-layer and grows as $n^{3/2}$; it does not explain why pivot rows matter more than others [IntactKV, reader's comments on the theory].

**A bias decomposition.** $\mathrm{Attention}_t=\sum_{i\notin\mathcal S}p^t_iv_i+\sum_{i\in\mathcal S}p^t_iv_i$. For sink tokens $p^t_i$ is large and nearly independent of the query position $t$, so the second term is approximately a per-head constant vector, a bias [KVSink, Eq. 9, p.7]. Evidence: the average cosine similarity of that term across tokens is about 1.0 for almost every head in layers 2-30 of Llama-2-7B [KVSink, Fig. 6a, p.7]. Quantization error on sink keys and values therefore perturbs a bias added to every later token in every sink-using head: coherent, not averaging out.

This second statement is the better explanation, and it also explains an awkward measurement: under dynamic per-token quantization, groups containing sink tokens have about $20\times$ *lower* MSE than normal groups (0.07 against 1.38 at 4 bits) because sink keys and values have small norm [KVSink, Table 1, p.6, and the note's reading]. MSE is a poor proxy for damage here.

---

## 3. Historical development: what each paper added

The order below is the order of ideas; dates are the arXiv stamps recorded in the notes.

**LLM.int8 (arXiv Aug 2022).** Named the phenomenon and gave the first working fix. Contribution: (i) outlier features are sparse, systematic, and live in the feature dimension that vector-wise scaling cannot reach; (ii) exact mixed-precision decomposition with a magnitude threshold; (iii) the observation that outlier emergence looks like a phase shift in parameter count but is smooth in perplexity [LLM-int8, Sec. 3-4; Fig. 3]. No calibration, no data. Limit: slower than FP16 below about 6.7B [LLM-int8, Table 5, p.18].

**SmoothQuant (arXiv Nov 2022).** Replaced run-time decomposition by an offline diagonal equivalent transform so the model runs on a plain per-tensor static INT8 kernel. Contribution: the hardware argument of Section 2.2, and the one-parameter migration rule. Everything is W8A8 [SmoothQuant, 2/3/4-bit section].

**Outlier Suppression+ (arXiv Apr 2023).** Added the per-channel shift for one-sided outliers and replaced the range-balancing heuristic by an output-error objective over a one-parameter family of scales. Pushed standard static quantization to 6 bits on OPT and per-token 4 bits on LLaMA [OutlierSuppressionPlus-Corrected, Tables 2-3].

**AWQ (arXiv Jun 2023), weight-only side.** Same diagonal transform, used to protect salient weight columns instead of flattening activations: $s=s_X^\alpha$, grid-searched against the layer output [AWQ, Eq. 4-5]. Belongs to the weight-only chapter; here it is the bridge between SmoothQuant and OWQ.

**OWQ and SpQR (arXiv Jun 2023).** Two outlier-preserving weight formats published within days of each other [OWQ, arXiv 2306.02272; SpQR, arXiv 2306.03078]. OWQ: structured, whole columns in FP16 chosen by $H_{jj}\|E_{:,j}\|^2$, placed last so GPTQ's compensation flows into them, plus a clipped range for the rest. SpQR: unstructured, individual weights chosen by the OBS score inside the GPTQ sweep, plus very small groups made affordable by quantizing the group statistics themselves.

**OmniQuant (arXiv Aug 2023).** Made scale, shift, attention scale and clipping learnable against a block-output loss, initialised from SmoothQuant and OS+ [OmniQuant, Sec. 4.1, p.7]. First of these methods to report W2A16 and W4A4 with a calibration-level budget.

**Atom (arXiv Oct 2023).** Returned to mixed precision for W4A4 serving: 128 outlier channels in INT8, the rest INT4 in groups of 128 with dynamic scales [Atom-verified, Sec. 4].

**IntactKV (arXiv Mar 2024).** Identified token-specific outliers at pivot tokens as a second population and showed that supplying the full-precision KV cache of [BOS] (or a system prompt) improves every weight quantizer it was tried on [IntactKV, Tables 1-2].

**CalibrationOutliers (arXiv May 2024).** Asked whether the premise still holds: OPT-6.7B is the only one of six models hurt by naive W8A8 or by nonsense calibration data at 4 bits [CalibrationOutliers, Findings 1-3; Sec. 4.4].

**MagR (arXiv Jun 2024) and AdpQ (arXiv May 2024).** Two attempts to handle weight range without an activation-side transform: MagR by optimisation inside the calibration near-kernel, AdpQ with no data at all.

**PrefixQuant (arXiv Oct 2024).** Turned IntactKV's observation into a method for activations: choose a prefix so that all token outliers land in it, cache its KV in full precision, and static per-tensor activation quantization becomes viable [PrefixQuant, Sec. 4].

**KVSink (arXiv Aug 2025).** Gave the mechanism (bias view, QKV suppression, write-hold-erase life cycle of the massive activation) and a detector for sinks at non-initial positions, for KV-cache quantization [KVSink, Sec. 3-4].

Two lineages run through this list. The diagonal lineage (SmoothQuant, OS+, AWQ, OmniQuant) is superseded for W4A4 by rotations in the later comparisons the notes record (Section 6.3). The outlier-isolation lineage (LLM.int8, OWQ, SpQR, Atom, IntactKV, PrefixQuant, KVSink) keeps being rediscovered at a new granularity: channel, column, single weight, token.

---

## 4. Algorithms in consistent pseudocode

Conventions: `X` is $d_{in}\times n$; `W[:, j]` is the weight column for input channel `j`; `absorb(D, c)` folds $D^{-1}$ and $c$ into the producer of `X` (LayerNorm affine parameters, or the output rows and bias of the preceding linear); `Q_b` is a uniform quantizer with $b$ bits and the stated range rule.

### 4.1 Mixed-precision decomposition (LLM.int8)

```
MIXED_MATMUL(X, W, theta = 6.0):                     # inference time, per call
    O      = { j : max_t |X[j, t]| > theta }         # found on this input
    Y_hi   = W[:, O] @ X[O, :]                       # FP16
    Xr, Wr = X[notO, :], W[:, notO]
    cx[t]  = max_j |Xr[j, t]|                        # per token
    cw[i]  = max_j |Wr[i, j]|                        # per output channel
    Xq     = round(127 * Xr / cx[None, :])
    Wq     = round(127 * Wr / cw[:, None])
    Y_lo   = (Wq @ Xq) * outer(cw, cx) / 127^2       # INT8 product, INT32 accumulate
    return Y_hi + Y_lo
```
[LLM-int8, Sec. 3.1-3.2, reconstructed pseudocode]. The paper does not say how FP16 weights for a data-dependent $O$ coexist with an 8-bit footprint; the note flags its account of the released code as [FROM MEMORY] [LLM-int8, Hidden assumptions].

### 4.2 Scale migration (SmoothQuant)

```
SMOOTH(model, calib, alpha):
    a[site][j] = max over calib tokens of |X_site[j, t]|      # FP model, one pass
    for each site (LayerNorm output -> consumer linears W_1..W_m):
        w[j] = max over consumers and rows of |W_k[i, j]|     # across consumers: [FROM MEMORY]
        s[j] = a[j]^alpha / w[j]^(1 - alpha)
        for k: W_k[:, j] *= s[j]
        absorb(diag(s), c = 0)
    quantize: W per-tensor INT8; X per-tensor static (O3) / per-tensor dynamic (O2) / per-token dynamic (O1)
    alpha: grid search on a held-out subset
```
[SmoothQuant, Sec. 4-5.1, Table 2]. The max across consumers sharing one input is flagged [FROM MEMORY] in the note.

### 4.3 Shift then thresholded scale (Outlier Suppression+)

```
OS_PLUS(site X with consumer M, grid K):
    c[j]  = (max_t X[j, t] + min_t X[j, t]) / 2               # skipped if the model has no bias
    best  = inf
    for k = 1..K:
        theta = max(|X - c|) * k / K
        s[j]  = max(1, max_t (X[j, t] - c[j]) / theta)
        L     = || Q(M ; W diag(s)) applied to Q(diag(s)^-1 (X - c)) + bias(b + W c)  -  M(X) ||^2
                # M = one linear (Eq. 6) or the attention output with q/k/v sharing s (Eq. 7)
        if L < best: best, s* = L, s
    W[:, j] *= s*[j];  b += W c;  absorb(diag(s*), c)
    then ordinary range calibration (MinMax, or token-wise clipping)
```
[OutlierSuppressionPlus-Corrected, Algorithm 1, p.15]. $K$ is not stated anywhere in the PDF per the note.

### 4.4 Learnable equivalent transform and clipping (OmniQuant)

```
OMNIQUANT(model, calib):
    X_fp = X_q = calib inputs to block 1
    for block B in model:
        T    = B(X_fp)                                         # FP block on FP stream
        init s from SmoothQuant, c from OS+, s_a = 1, gamma = beta = 1
        for epoch in 1..E:                                     # E = 20; 40 for W2A16
            for (x_q, t) in (X_q, T):
                B' = B with: W <- W diag(s), b <- b + W c at 4 site pairs;
                             q,k <- scaled by s_a;
                             weights quantized with range (gamma*max, beta*min);
                             activations quantized MinMax
                loss = || t - B'(x_q) ||^2
                AdamW step on (s, c, s_a) lr 1e-2 and (gamma, beta) lr 5e-3
        freeze B' ; X_fp = T ; X_q = B'(X_q)                   # quantized stream
```
[OmniQuant, Algorithm 1, p.13; Sec. 4.1, p.7]. Site pairs: [ln1,(q,k,v)], [v,out], [Q,K], [ln2,fc1]; no transform at fc2 [OmniQuant, p.15].

### 4.5 Weak columns (OWQ)

```
OWQ(W, H, k, b):
    E0    = W - RTN_b(W)
    score = diag(H) * colnorm2(E0)                             # H_jj * ||E0[:, j]||^2
    weak  = top-k columns by score
    permute weak columns to the end
    (Delta, z) = grid search minimising || W - clip_RTN(W) || over non-weak columns   # weight-space
    GPTQ on non-weak columns with that range; compensation updates also land on weak columns
    store: low-bit matrix (weak columns zero-filled), FP16 weak columns, k indices
```
[OWQ, pp.3-5 and App. D.2]. Which quantizer defines `E0` is not specified in the text [OWQ, Limitations].

### 4.6 Sparse-quantized representation (SpQR)

```
SPQR(W, X, b, g1, g2, tau, damp):
    H   = 2 X X^T ;  C = Cholesky((H + damp I)^-1)
    for block of g1 consecutive columns B:
        O      += { (i, j in B) : err_block(all) - err_block(without j) > tau }   # leave-one-out
        (s, z)  = min/max per group of g1, fitted with outliers excluded
        (s, z)  = dequant(quant_3bit(s, z ; groups of g2))                         # bilevel
        for j in B:
            q        = Q(W[:, j]; s, z)
            e        = (W[:, j] - q) / C[j, j] * (1 - is_outlier[:, j])            # outliers: zero error
            W[:, j:] -= outer(e, C[j, j:])                                         # GPTQ update
    return codes, quantized stats, sparse FP16 { W[i, j] : (i, j) in O }
```
[SpQR, Alg. 1, p.7]. The trailing-update index range is the note's reading and is flagged [FROM MEMORY]. Outlier positions receive compensation and are stored as adjusted values, not original weights [SpQR, Sec. 4.1, p.6].

### 4.7 Magnitude reduction (MagR)

```
MAGR(W_hat, H, lambda, K = 150):
    eta = 1 / lambda_max(H) ;  W = W_hat
    repeat K times:
        V = W - eta * (W - W_hat) H                 # gradient step on the fidelity term
        W = V - eta*lambda * proj_L1ball_per_channel(V / (eta*lambda))
    return W                                        # then RTN or GPTQ with Delta = rho*(max-min)/(2^b - 1)
```
[MagR, Algorithms 1-2, pp.6-7; step shrink p.8].

### 4.8 Full-precision prefix (IntactKV, PrefixQuant) and sink detection (KVSink)

```
INTACT_KV(fp_model, q_model, prefix):               # prefix = [BOS] or a fixed system prompt
    KV0 = fp_model(prefix).past_key_values          # once; fp_model may then be discarded
    optional: train KV0 by AdamW on 1/2 * sum_l || f_l(W, x) - f_l(W_hat, x; KV0) ||^2
    serve: q_model(input[len(prefix):], past_key_values = KV0)

PREFIXQUANT_FIND_PREFIX(fp_model, calib, eta1 = 64):
    M[i]  = max_c |X[c, i]| per token i ;  R[i] = M[i] / median(M)
    o     = ceil( max over blocks of mean count of { i : R[i] > eta1 } )
    prefix = o most frequent outlier token texts (position 0 excluded from the count), then [BOS]
    cache prefix KV in full precision; then static per-tensor activation quantization,
    grid-search init, block-wise fine-tuning of weights and quantizer parameters

KVSINK(prefill, l_E, channel c, budget k):
    run prefill; at layer l_E:  S = indices of top-k |H_l[c, t]| over tokens t
    for layers after l_E: keep K, V of tokens in S in FP16; quantize the rest
    static calibration: exclude sink tokens from range statistics
```
[IntactKV, Fig. 3b and Sec. 3.2; PrefixQuant, Sec. 4.2 and Eq. 3; KVSink, Algorithm 1, p.18, Table 3]. IntactKV requires the prefix to start at token 0 and be contiguous [IntactKV, p.4]; KVSink does not, but only detects during prefill [KVSink, p.8].

---

## 5. Why each approach works or fails

**Decomposition works because it is exact and addresses the right index.** The outlier channels are removed from the sum the INT8 range has to cover. It fails on cost: data-dependent $O$ needs a gather and a second matmul, and LLM.int8 is slower than FP16 until the model dimension saturates the GPU, with only the 13B and 175B sizes faster [LLM-int8, App. D.1, p.17; Table 5]. SmoothQuant measures LLM.int8 at 237.1 ms against 152.6 ms FP16 for OPT-13B at length 256 [SmoothQuant, Table 11, p.9].

**Scale migration works at 8 bits because 8 bits has slack on the weight side.** Weights are flat, so they can absorb a factor of $\sqrt{a_j/w_j}$ in a few columns and still be representable. It fails below 8 bits for three reasons the notes document.

1. *The weight side runs out of slack.* At INT6 with per-tensor weights SmoothQuant collapses from OPT-30B upward (LAMBADA 13.4, 0.0, 0.5 for 30B/66B/175B) [OutlierSuppressionPlus-Corrected, Table 2, p.7]. ZeroQuant-V2 states SmoothQuant "can only work for W8A8" and was not better than alternatives for INT4 weights, without numbers [ZeroQuant-V2-verified, p.3 and footnote 2, p.5, grep-level reading].
2. *Range balance is not output error* (Section 2.5; [OutlierSuppressionPlus-Corrected, Table 6]).
3. *A single extreme value makes $s_j$ huge and manufactures a weight outlier.* DuQuant reports this at the FFN down-projection input, where massive values of about 1400 appear in Llama-2-7B layer 1 [DuQuant, pp.2-3, grep-level reading]. QServe reports that for block-output modules the best migration strength is near 0, "very different from the observations in SmoothQuant" [QServe, p.7, grep-level reading].

**The shift works where there is a bias and one-sided channels.** Removing it from full OS+ costs 1.0 PIQA and 2.9 Winogrande on OPT-66B INT6 and 2.1 SST-2 on BERT INT4 [OutlierSuppressionPlus-Corrected, Tables 4-5, p.8]; from OmniQuant it costs 0.60 perplexity on LLaMA-13B W4A4 and 1.99 on OPT-13B W4A4 [OmniQuant, Table A4, p.15]. Scaling is still the dominant component [OutlierSuppressionPlus-Corrected, p.8]. The shift is unavailable for LLaMA under OS+ [OutlierSuppressionPlus-Corrected, App. C.1], yet OmniQuant's Table A4 reports a shifting ablation on LLaMA-13B; the notes do not say how OmniQuant realises the shift there, so I leave the discrepancy open.

**Learning the transform works for weight-and-activation and is close to irrelevant for weight-only on LLaMA.** On LLaMA-13B W3A16, clipping alone gives 5.68 and adding the learnable transform gives 5.65; for W4A4, removing the transform gives 5.4e3 [OmniQuant, Table A3, p.15]. OmniQuant therefore disables the transform for LLaMA weight-only, so its LLaMA weight-only columns are learned-clipping results [OmniQuant, Sec. 4.1; Hidden assumptions]. The transform matters where activations are quantized, and most at the LayerNorm outputs: removing the [ln1,(q,k,v)] pair costs 7.0 perplexity on LLaMA-7B W4A4, each other pair 0.2-1.6 [OmniQuant, Table A5, p.15].

**Learned clipping works because it is tied to the moving range.** PACT and LSQ are worse than plain MinMax at W4A4 (18.25 and 15.03 against 14.49) and LWC is 11.26 [OmniQuant, Table A14, p.20]. Clipping in general fails when applied to the outlier columns themselves: the same range search that takes OWQ from 12.14 to 11.21 takes plain GPTQ from 12.88 to 48.26 on OPT-6.7B [OWQ, p.5]. Clipping is safe only after the outliers have been given another home.

**Column preservation works because the sensitive columns are few and nearly all the gain is in the first handful.** OPT-6.7B: 3.005 bits gives 11.38, 3.01 gives 11.22, 3.3 gives 11.13 [OWQ, Table 8, p.8]. It fails silently when the wrong layers get the budget: weak columns must be kept in both key and query projections (Wk+Wq 11.26; Wq+Wv 111.57; Wk+Wv 19.87) [OWQ, Table 13, p.12].

**Unstructured preservation works because sensitivity is not purely column-structured and because the kept weights double as compensation sinks.** Unstructured outliers reduce perplexity faster per bit than whole rows or the column criterion [SpQR, Figure 4, p.10; prose only, no numbers extractable]. In some cases 1% of weights account for over 75% of total quantization error [SpQR, Sec. 4.1, p.6]. But the larger part of SpQR's gain is not the outliers: bilevel 3-bit with no outliers at 3.63 bits already beats 4-bit GPTQ on LLaMA-65B (3.74 against 3.83 WikiText-2) [SpQR, Table 3, p.10], and the optimal outlier fraction is 0.2-0.5% [SpQR, App. E, p.19].

**MagR works when the calibration input has a large near-kernel and the bit-width is low.** Fraction rank (singular values above 1% of the largest) averages 70-84% across LLaMA layers with minima of 0.1-1.42% [MagR, Table 2, p.5]. Largest clean effect: Llama-2-7B W3A16 RTN 539.48 to 8.66 [MagR, Table 3, p.8]. It is structurally exposed to calibration overfitting, since the kernel of a finite sample is larger than that of the activation distribution; the paper does not test this [MagR, note's observation].

**AdpQ works only where group-wise RTN is already nearly lossless.** At "4-bit" it uses 4.60-4.81 bits and ties AWQ at 4.25 bits on LLaMA-7B (5.78 against 5.78) [AdpQ, Table 4, p.9]; SpQR is better in every perplexity cell at near-equal bits [AdpQ, Table 4 and note].

**The prefix works because token outliers are few, position-stable under a fixed prefix, and because their cached keys and values are benign.** With the prefix, Llama-2-7B down_proj max(top-1/median) falls from 4161 (461 after rotation) to 2.4 [PrefixQuant, pp.5-6]. Pivot keys and values have much smaller range than non-pivot ones (LLaMA-7B AbsMax 3.15 against 13.91 for K) [IntactKV, Table 15, p.18]; the massive values are in the residual stream, not in the cache. It fails when the prefix content is wrong: a random prefix gives 66.51 perplexity on Llama-2-7B W4A4KV4 where the chosen one gives 6.22 [PrefixQuant, Table 10, p.13]. And it does not fix everything: lower-outlier ratios at o_proj inputs stay at 7.9-12.3 across models with the prefix [PrefixQuant, Figures 9-19, appendix, not discussed by the paper].

**Block-wise reconstruction does not substitute for outlier handling.** With zero prefix tokens, block-wise fine-tuning recovers Llama-2-7B static W4A4KV4 only from 333.52 to 17.63; with two prefix tokens and no fine-tuning it is 6.21 [PrefixQuant, Table 9, p.13]. Atom, a local method with mixed precision, beats block-wise-trained OmniQuant by a wide margin at W4A4 [Atom-verified, Table 2 and note's reading]; this comparison mixes method with granularity (Section 6.3).

---

## 6. Empirical evidence compared across papers

Standing caveat for every cross-paper row below: models, calibration sets, weight granularity (per-tensor, per-channel, group), activation granularity (per-tensor static, per-token dynamic, per-group dynamic), which activations are left unquantized, and evaluation protocol all differ. Rows from different notes are not like-for-like unless stated.

### 6.1 W8A8: all outlier methods are near-lossless; naive and per-token are not

OPT-175B [SmoothQuant, Table 3, p.6]:

| Method | Weight / activation scheme | Avg. acc. (7 tasks) | WikiText PPL |
|---|---|---|---|
| FP16 | - | 66.9 | 10.99 |
| Naive W8A8 | per-tensor / per-tensor dynamic | 35.5 | 93080 |
| ZeroQuant | group-wise / per-token dynamic | 35.8 | 84648 |
| Outlier Suppression | per-tensor / per-tensor static | 36.0 | 96151 |
| LLM.int8 | per-channel / per-token dynamic + FP16 | 66.7 | 11.10 |
| SmoothQuant-O1 | per-tensor / per-token dynamic | 66.5 | 11.11 |
| SmoothQuant-O3 | per-tensor / per-tensor static | 66.8 | 11.17 |

Schemes from [SmoothQuant, Table 2, p.5]. Model dependence at W8A8, same source [SmoothQuant, Table 4, p.6]: naive W8A8 scores 32.3 on OPT-175B, 64.2 on BLOOM-176B, 26.9 on GLM-130B against FP16 71.6 / 68.2 / 73.8 (column task sets differ). So "naive W8A8 collapses" was never universal even in the paper that popularised it.

LLM.int8's own evidence stops at 13B for perplexity: C4 perplexity 12.45 for both FP32 and LLM.int8 at 13B, against 19.08 (absmax), 13.94 (zeropoint), 16.48 (absmax vector-wise), 13.47 (zeropoint vector-wise) [LLM-int8, Table 1, p.6]. Its 175B claim rests on a zero-shot accuracy plot [LLM-int8, Figure 1, and Hidden assumptions].

### 6.2 6-bit static: where the scale rule starts to matter

OPT, per-tensor weights and per-tensor static activations ("INT6"), LAMBADA accuracy [OutlierSuppressionPlus-Corrected, Table 2, p.7]:

| Model | FP16 | SmoothQuant INT6 | OS+ INT6 |
|---|---|---|---|
| OPT-13B | 68.6 | 65.2 | 65.7 |
| OPT-30B | 71.5 | 13.4 | 69.6 |
| OPT-66B | 73.9 | 0.0 | 72.7 |
| OPT-175B | 74.7 | 0.5 | 74.2 |

Single source, so like-for-like within the table; the SmoothQuant numbers are OS+'s re-implementation with $\alpha$ searched "for lower bits" [OutlierSuppressionPlus-Corrected, pp.17-18]. The note records an internal inconsistency in this paper between its Table 2 and Table 9 on ZeroQuant LAMBADA INT8*, so the ZeroQuant cells should be used with care.

### 6.3 W4A4 on LLaMA: the diagonal methods against everything else

LLaMA-1-7B, WikiText-2 perplexity, FP16 5.68:

| Method | PPL | Setting as recorded | Source |
|---|---|---|---|
| MinMax | 473.97 | per-token dynamic; last FFN input unquantized | [OutlierSuppressionPlus-Corrected, Table 3, p.8] |
| SmoothQuant | 16.87 | same | [OutlierSuppressionPlus-Corrected, Table 3, p.8] |
| OS+ (scaling only, no shift) | 14.17 | same | [OutlierSuppressionPlus-Corrected, Table 3, p.8; App. C.1] |
| SmoothQuant | 52.85 | per-token dynamic; last FFN input quantized | [OutlierSuppressionPlus-Corrected, Table 10, p.18] |
| OS+ | 40.32 | same | [OutlierSuppressionPlus-Corrected, Table 10, p.18] |
| SmoothQuant | 25.25 | per-channel W, per-token A, re-run by OmniQuant authors; Softmax output 16-bit | [OmniQuant, Table A23, p.25] |
| OmniQuant | 11.26 | same | [OmniQuant, Table A23, p.25] |
| SmoothQuant | 22.62 | Atom's re-implementation, $\alpha$ grid-searched, best per benchmark | [Atom-verified, Table 2, p.8; Hidden assumptions] |
| OmniQuant | 11.59 | as quoted by Atom | [Atom-verified, Table 2, p.8] |
| W4A4 RTN | 2315.52 | per-channel W, per-token A | [Atom-verified, Table 3, p.10] |
| + 128 outlier channels FP16 | 11.34 | cumulative | [Atom-verified, Table 3, p.10] |
| + outliers INT8 | 11.39 | cumulative | [Atom-verified, Table 3, p.10] |
| + group size 128 | 6.22 | cumulative | [Atom-verified, Table 3, p.10] |
| + clipping, GPTQ, KV INT4 (= Atom) | 6.16 | 4.25 effective bits by the paper's own footnote | [Atom-verified, Tables 2-3; footnote 1, p.6] |

What the table supports. (a) The same method label spans a factor of three depending on the harness: SmoothQuant W4A4 on this model is 16.87, 22.62, 25.25 or 52.85. (b) Keeping 128 channels in higher precision moves RTN from 2315.52 to 11.34, the same place OmniQuant's learned diagonal transform reaches (11.26). In this one ablation, channel isolation and a learned equivalent transform are worth about the same; the note observes that the remaining step to 6.2 comes from per-group dynamic scales, i.e. granularity [Atom-verified, Table 3 and note's reading]. The cross-source part of that comparison is my inference and is not like-for-like.

Llama-2-7B, WikiText-2 perplexity, FP16 5.47, W4A4 with 4-bit KV unless noted:

| Method | PPL | Notes | Source |
|---|---|---|---|
| SmoothQuant | 83.12 | W4A4; number copied from OmniQuant | [OmniQuant, Table A23; QuaRot, Table 1 caption, p.8] |
| OmniQuant | 14.26 | W4A4; copied likewise | [OmniQuant, Table A23; QuaRot, Table 1, p.8] |
| OmniQuant | 14.61 | as listed in Atom's table (disagrees with the row above) | [Atom-verified, Table 4, p.11] |
| QUIK-4B | 8.87 | 256 outlier features; run in a degraded all-4-bit configuration per the note | [QuaRot, Table 1, p.8; note line on baselines] |
| Atom-128G | 6.03 | 128 outlier features in INT8 | [QuaRot, Table 1, p.8; Atom-verified, Table 4] |
| QuaRot | 6.10 | 0 outlier features, GPTQ | [QuaRot, Table 1, p.8] |
| QuaRot-128G | 5.93 | 0 outlier features | [QuaRot, Table 1, p.8] |
| QuaRot | 6.19 | re-run on Pile calibration | [PrefixQuant, Table 2, p.7] |
| DuQuant | 6.20 | re-run on Pile | [PrefixQuant, Table 2, p.7] |
| SpinQuant | 5.95 | calibrated on WikiText2, greyed in the source | [PrefixQuant, Table 2, p.7] |
| PrefixQuant-O1 | 5.93 | dynamic per-token A; rotation + prefix + block-wise fine-tuning of all weights | [PrefixQuant, Table 2, p.7] |
| PrefixQuant-O2 | 6.01 | static per-tensor A | [PrefixQuant, Table 2, p.7] |

The diagonal methods are an order of magnitude behind on this benchmark, but every method within 0.3 of the best either keeps channels in higher precision, rotates, or prepends a full-precision prefix, and most use per-token or per-group dynamic activation scales. The notes contain no result in which a diagonal transform alone is evaluated at W4A4 with group-wise dynamic activation scales, so "diagonal transforms fail at W4A4" is established only for per-channel-weight, per-token-activation settings. (My inference from the gap in the evidence.)

Asymmetric bit-widths show where the difficulty is: LLaMA-1-7B W4A8 5.87, W4A6 6.09, W8A4 10.27, W4A4 11.26 under OmniQuant [OmniQuant, Table A17, p.22; Table A23]. Activation bits dominate.

### 6.4 Weight-only: outlier-preserving formats near 3 and 4 bits

LLaMA-1-7B, WikiText-2 perplexity, FP16 5.68 (5.67 in AdpQ's table):

| Method | Avg bits | PPL | Calibration recorded | Source |
|---|---|---|---|---|
| RTN | 4 | 6.43 | - | [SpQR, Table 1, p.9] |
| RTN | 4 | 6.29 | - | [OWQ, Table 2, p.6] |
| GPTQ | 4 | 6.13 | not stated whether RedPajama or C4 | [SpQR, Table 1; note on calibration] |
| GPTQ (TS+AO) | 4 | 6.10 | 128 x 2048 C4 | [OWQ, Table 2; p.5] |
| OWQ | 4.01 | 5.94 | 128 x 2048 C4 | [OWQ, Table 2] |
| OmniQuant (LWC only) | 4 (per-channel) | 5.86 | 128 x 2048 WikiText2 | [OmniQuant, Table 1, p.7] |
| OmniQuant (LWC only) | W4A16g128 (4.16 by its Table A15) | 5.77 | same | [OmniQuant, Tables 1, A15] |
| AdpQ | 4.81 | 5.78 | none | [AdpQ, Table 4, p.9] |
| SpQR | 4.63 | 5.73 | RedPajama; sample count not stated in the PDF, 128 x 2048 flagged [FROM MEMORY] | [SpQR, Table 1; calibration section] |
| MagR+GPTQ | 4 (per-channel) | 6.03 | not stated in the PDF | [MagR, Table 6, p.15] |
| SpQR | 3.94 | 5.87 | RedPajama | [SpQR, Table 1] |
| AdpQ | 3.97 | 6.07 | none | [AdpQ, Table 4] |
| OWQ | 3.1 | 6.41 | C4 | [OWQ, Table 2] |
| OWQ | 3.01 | 6.66 | C4 | [OWQ, Table 2] |
| OmniQuant (LWC only) | W3A16g128 (3.15) | 6.15 | WikiText2 | [OmniQuant, Tables 1, A15] |
| OmniQuant (LWC only) | 3 (per-channel) | 6.49 | WikiText2 | [OmniQuant, Table 1] |
| MagR+GPTQ | 3 (per-channel) | 6.86 | not stated | [MagR, Table 6] |
| GPTQ | 3 | 8.13 / 8.06 | C4 / as quoted by OmniQuant | [OWQ, Table 2] / [OmniQuant, Table 1] |

Not like-for-like: three different calibration corpora, one data-free method, and OmniQuant's headline metric is in-distribution with its calibration set [OmniQuant, Hidden assumptions]. RTN at 4 bits differs between sources (6.43 against 6.29), which bounds how finely the rest can be compared. With those caveats: (a) at about 4 bits everything with any outlier or range treatment lands in 5.73-5.94, a spread comparable to the between-source RTN gap; (b) the 3-bit region is where treatments separate, and where bit accounting decides the ranking: SpQR's 5.87 uses 3.94 bits and AdpQ's 6.07 uses 3.97, while OWQ's 6.66 and OmniQuant's 6.49 use about 3.0.

OmniQuant's own matched-bit table concedes it is "slightly worse than SqueezeLLM" (4.16 bits 5.77 against 4.27 bits 5.77 and 4.07 bits 5.79; 3.15 bits 6.15 against 3.24 bits 6.13) and better than SpQR at 3.94 bits (5.87) [OmniQuant, Table A15, p.21]. SqueezeLLM itself was not read: the note filed under that name records that the PDF was a different paper [SqueezeLLM note, first line].

Where structured against unstructured can be compared within one source, [OWQ, Table 6, p.8] gives OPT-6.7B WikiText-2: GPTQ 3-bit 12.76, GPTQ 3-bit g128 11.55, OWQ 3.01 11.22, OWQ 3.01 g128 11.16; and LLaMA-7B: 8.08, 6.56, 6.65, 6.40. On LLaMA-7B plain grouping at g128 slightly beats 3.01-bit OWQ, contrary to the paper's framing [OWQ, note on Table 6].

### 6.5 Token outliers

Ablation on Llama-3-8B, WikiText-2 perplexity [PrefixQuant, Table 5, p.8]:

| Step (cumulative) | Activation quant | W4A8KV4 | W4A4KV4 |
|---|---|---|---|
| RTN | dynamic | 12.66 | 1282.34 |
| + rotation | dynamic | 10.88 | 24.98 |
| + grid-search init | dynamic | 9.08 | 11.70 |
| + prefixed outliers | dynamic | 6.81 | 7.53 |
| + block-wise fine-tuning | dynamic | 6.59 | 7.23 |
| static instead of dynamic, no prefix | static | 29.07 | 141.02 |
| + prefixed outliers | static | 6.90 | 7.93 |
| + block-wise fine-tuning | static | 6.62 | 7.41 |

The prefix is the dominant step in both regimes, and it is what makes static quantization usable.

Full-precision [BOS] cache on top of weight-only quantizers, INT3 g128, C4 perplexity, LLaMA-7B / Llama-2-7B [IntactKV, Table 1, p.6]:

| Base quantizer | Base | + IntactKV[B] |
|---|---|---|
| RTN | 9.15 / 8.97 | 8.52 / 8.61 |
| GPTQ | 8.59 / 9.58 | 8.30 / 9.27 |
| OmniQuant | 8.26 / 8.35 | 8.25 / 8.33 |
| AWQ | 8.26 / 8.31 | 8.12 / 8.18 |

The gain shrinks as the base quantizer improves and is near zero on OmniQuant. The baselines are calibrated on different corpora and the perplexity protocol replaces the first token of each segment by [BOS], so absolute values are not comparable with other papers; the within-row deltas are [IntactKV, Calibration setup; Hidden assumptions]. Largest effect in the paper: GPTQ on Llama-3-8B, C4 51.69 to 13.08, unexplained [IntactKV, Table 8, p.13]. At 4 bits the gains are within what looks like noise [IntactKV, Tables 11-12 and note].

KV-cache quantization at 2 bits, WikiText-2 perplexity [KVSink, Table 2, p.9]:

| Method | Llama-2-7B | Llama-2-13B | Llama-3-8B |
|---|---|---|---|
| FP16 | 5.12 | 4.57 | 5.75 |
| KVQuant | 7.46 | 16.26 | 7.31 |
| + KVSink-5 | 6.52 | 5.10 | 6.77 |
| KVQuant-1% | 5.53 | 4.80 | 6.37 |
| + KVSink-5 | 5.44 | 4.71 | 6.22 |

Gains shrink monotonically as more numerical outliers are kept in FP16. KVQuant's own sink-awareness ablation shows the same bit-width dependence: nuq4 LLaMA-7B 5.72 to 5.72, nuq3 5.94 to 5.87, nuq2 8.47 to 7.23 [KVQuant, Table 13, p.20, grep-level reading].

### 6.6 Does it still matter in modern models?

There are no numbers to tabulate: [CalibrationOutliers] publishes charts only and the note could not read values. Its prose claims: naive W8A8 degrades only OPT-6.7B among OPT-6.7B, Llama-1/2-7B, Llama-3-8B, Mistral-7B, Command-R-35B; activation distributions narrow from OPT to Llama-1 to Llama-2 to Llama-3; Mistral-7B has the smallest maximum outliers [CalibrationOutliers, Sec. 4.4-4.5]. Tested at W4A16 (GPTQ, AWQ, g128) and W8A8 only.

Evidence pointing the other way from other notes, none of it like-for-like with that paper: static W4A4 on Llama-3-8B without a prefix is 141.02 [PrefixQuant, Table 5]; SmoothQuant W4A4 on Llama-3-8B is 210.19 as quoted by DuQuant [DuQuant, Table 5, p.8, grep-level reading]; A separate datum that is **not** activation-outlier evidence, because it is weight-only quantization: 3-bit GPTQ on Llama-3-8B reaches C4 51.69 without a [BOS] cache [IntactKV, Table 8]; it bears on sink tokens entering the calibration Hessian (open problem 9), not on activation ranges. Section 9.2 discusses how these fit together.

---

## 7. Computational and memory cost

Quantization-time cost (hardware differs per row; not comparable as speed claims):

| Method | Cost recorded | Source |
|---|---|---|
| LLM.int8 | none; load and convert | [LLM-int8, Compute cost] |
| SmoothQuant | not reported ("quick grid search") | [SmoothQuant, Compute cost] |
| OS+ | about 20 min for OPT-175B; hardware not stated | [OutlierSuppressionPlus-Corrected, p.9] |
| OmniQuant | 1.1 / 2.2 / 4.5 / 8.9 h weight-only and 1.6 / 3.3 / 7.3 / 14.4 h W+A for LLaMA-7B/13B/30B/65B, one A100-80G; about $5\times$ GPTQ | [OmniQuant, Table A12, p.17] |
| OWQ | OPT-66B under 3 h on one A100 | [OWQ, p.7] |
| SpQR | LLaMA-65B about 4.5 h (A100), about 6 h (A6000) | [SpQR, Sec. 5, p.9] |
| MagR | preprocessing about 15 min / 30 min / 3.5 h for 7B/13B/70B; MagR+GPTQ 35 min / 70 min / 7.5 h; with the 2-bit coordinate-descent refinement 2.5 / 5.5 / 31 h | [MagR, Table 5, p.10] |
| AdpQ | 57 / 116 / 470 s for LLaMA-7B/13B/30B on one V100; AWQ 838 / 1608 / 3740 s, SpQR 10901 / 20502 / 24069 s in the same table | [AdpQ, Table 1, p.7] |
| IntactKV | one FP forward over the prefix; calibration about 10 min (7B), under 20 min (13B), hardware not named | [IntactKV, Compute cost] |
| PrefixQuant | find prefix 0.2 min, grid init 0.7 min, fine-tuning 2.2 h (Llama-3-8B); 1 min, 12 min, 17 h (Llama-3-70B), one A100-80G | [PrefixQuant, Table 6, p.12] |
| KVSink | 0.04-0.05 ms added to prefill of 4K tokens | [KVSink, Table 4, p.17; cell mapping reconstructed in the note] |

Inference cost:

- **Diagonal transforms: zero** after fusion, except Post-LN residuals (extra channel-wise multiply-add in BERT) [OutlierSuppressionPlus-Corrected, pp.4, 9]. SmoothQuant-O3 gives up to $1.51\times$ speed-up and $1.96\times$ memory saving in PyTorch, up to $1.56\times$ in FasterTransformer [SmoothQuant, Figures 8-9; series assignment inferred in the note]. ReLU, Softmax and LayerNorm stay FP16 [SmoothQuant, Fig. 6].
- **Run-time decomposition:** $0.14\times$ to $1.81\times$ FP16 matmul speed from 768 to 12288 model dimension [LLM-int8, Table 5]; end-to-end BLOOM-176B 253 ms against 239 ms per token at batch 1 [LLM-int8, Table 6].
- **Weak columns:** latency overhead up to 3.21% and memory 0.41% at 3.01 bits; 6.21% and 3.95% at 3.1 bits [OWQ, Tables 5, 8].
- **Unstructured sparse:** with PyTorch sparse kernels SpQR is slower than FP16 (30 against 47 tokens/s on 7B); a custom kernel gives 57 [SpQR, Table 4, p.11]. Sparse and dense matmuls are not fused [SpQR, Sec. 6].
- **AdpQ:** no inference measurements for its within-group index format [AdpQ, Compute cost].
- **Prefix:** no added latency, since prefill of the prefix is skipped [IntactKV, p.4]; memory is the FP16 KV of the prefix, e.g. 34 tokens is 0.13% of Vicuna-v1.5-7B's parameters [IntactKV, p.4]; KVSink-20 adds about 3.9% to a 2-bit cache at 4K context for Llama-2-7B [KVSink, Table 4 and note's arithmetic]. PrefixQuant-O2 W4A4 on Llama-2-7B: prefill $2.74\times$, decode $2.16\times$ FP16 on an RTX 3090, KV quantization excluded from the timing [PrefixQuant, "Figure 6", p.8].
- **MagR:** none; same format as GPTQ [MagR, Compute cost].

W4A4 and W6A6 results from the diagonal methods have no hardware numbers: OmniQuant did not deploy them for lack of kernel support and reports INT3/INT2 kernels as slow [OmniQuant, Table 3 and p.9]; OS+'s latency figure is INT8 only [OutlierSuppressionPlus-Corrected, Fig. 5].

---

## 8. Hidden assumptions and implementation tricks

**Which activations are actually quantized.**
- OS+'s main LLaMA table leaves the input of the last FFN layer unquantized; that input can exceed 600 in magnitude. The complete setting is in the appendix and is much worse (7B W4A4 14.17 against 40.32) [OutlierSuppressionPlus-Corrected, Tables 3, 10; p.7].
- OmniQuant keeps Softmax output at 16 bits in all "W4A4/W6A6" results; quantizing it to 4 bits takes average perplexity from 12.87 to 18.80 [OmniQuant, Table A7, p.16].
- PrefixQuant's prefix KV stays full precision, so "KV4" excludes those entries [PrefixQuant, p.5].
- LLM.int8 does not quantize the attention function, embeddings, norms or biases [LLM-int8, p.1 footnote 2, p.10].

**Granularity carried by the label.**
- SmoothQuant's later-added LLaMA results use per-token activations, and for Llama-2/Falcon/Mistral also per-channel weights, not the per-tensor static O3 scheme of the headline [SmoothQuant, Tables 6-7 and Hidden assumptions].
- OS+'s LLaMA results are per-token dynamic, a scheme the paper elsewhere marks as carrying extra overhead, with shifting switched off; so the paper's only 4-bit LLM tables contain neither of its two selling points (static, shift) [OutlierSuppressionPlus-Corrected, Hidden assumptions].
- OmniQuant's LLaMA weight-only numbers are LWC-only [OmniQuant, Sec. 4.1].
- OWQ's 3.01/4.01 rows for OPT-125M/350M use 0.05 extra bits; OWQ's effective bits assume the storage-favoured layout while the kernel uses the zero-filled one (3.012) [OWQ, Table 1 caption; App. B.2].
- SpQR's zero-shot tables use 3.45-3.52-bit configurations, not the 3.89-3.96-bit ones of the perplexity tables [SpQR, Table 7 note].
- AdpQ's "3-bit" is 3.89-3.97 bits, mostly with 4-bit outliers, plus 90-95% clipping of non-outliers [AdpQ, 2/3/4 bits].

**Statistics and their fragility.**
- Max and min-max statistics from small samples: SmoothQuant uses 512 Pile sentences for both scales and static ranges [SmoothQuant, Sec. 5.1]; OS+ appears to estimate shift and scale from one batch (32 samples for BERT) [OutlierSuppressionPlus-Corrected, p.6, note's reading]. Neither studies sensitivity.
- Static ranges are the distribution-shift weak point, not the smoothing factor: BLOOM-176B O3 loses 0.8% where dynamic O1/O2 match FP16, and GLM-130B needs top-2% token clipping [SmoothQuant, p.6].
- OS+ uses token-wise clipping for BERT and BLOOM with searched ratios; what data the ratios were searched on is not stated [OutlierSuppressionPlus-Corrected, p.17].
- Calibration on the evaluation distribution: OS+ calibrates LLaMA on WikiText2 and reports WikiText2 perplexity [OutlierSuppressionPlus-Corrected, App. C.1]; OmniQuant likewise, with a measured in-distribution advantage of 0.94 perplexity at W4A4 (11.23 against 12.17 with C4 calibration) [OmniQuant, Table A10, p.17].

**Initialisation and order.**
- OmniQuant depends on SmoothQuant/OS+ initialisation: scale init 1 costs 0.77 average perplexity [OmniQuant, Table A6].
- OWQ puts weak columns last so GPTQ compensation accumulates in them [OWQ, p.4]; SpQR notes the mirror-image artefact, that the rightmost columns under GPTQ's left-to-right order attract more outliers, and that it vanishes under shuffled order [SpQR, App. A, p.17].
- SpQR fits group statistics with outliers excluded, allows ranges that do not contain zero, and uses GPTQ's act-order permutation [SpQR, Hidden assumptions; Table 3].
- OWQ's range search minimises weight-space error, then GPTQ runs on top; it is not an output-error search [OWQ, p.5].

**Confounded tuning.**
- MagR's step-shrink $\rho$ is tuned per bit-width and granularity (0.8-0.85 at INT2, 0.9 at INT3, 1 at INT4) and baselines do not get it; $\rho<1$ also violates the no-clipping assumption of the motivating bound. The 2-bit per-channel headline adds 30 coordinate-descent iterations that baselines also do not get. The penalty $\lambda$ is unnormalised, so its meaning depends on the scale of $H$ and hence on the calibration token count, which the paper never states [MagR, Hidden assumptions].
- Baseline tuning in OS+: Percentile searched on the dev set [OutlierSuppressionPlus-Corrected, pp.17-18]. Atom's SmoothQuant baseline reports the best $\alpha$ per benchmark [Atom-verified, Hidden assumptions].
- OWQ's GPTQ baselines use true-sequential and act-order; OWQ rows do not [OWQ, p.5].

**Deployment assumptions of the prefix methods.**
- The prefix must be fixed and known in advance; a different system prompt requires regeneration from the full-precision model [IntactKV, Hidden assumptions].
- Each sequence loses 1-4 positions to the prefix, and no full-precision-with-prefix baseline is reported [PrefixQuant, Hidden assumptions].
- IntactKV's accuracy tables all use the size-1 [BOS] variant; the system-prompt variant is evaluated only on MT-Bench [IntactKV, Hidden assumptions].
- PrefixQuant's headline numbers include block-wise fine-tuning of all weights, closer to block-wise QAT than to classical PTQ [PrefixQuant, Hidden assumptions].
- KVSink uses a fixed budget $k$, not a threshold: with fewer true sinks it preserves arbitrary tokens, with more it misses some; sinks that first appear during decoding are never detected [KVSink, Hidden assumptions].

---

## 9. Competing explanations and contradictory evidence

### 9.1 Are outliers fixed in channel or in token?

LLM.int8, SmoothQuant and OS+ rest on fixed channels [LLM-int8, Sec. 4; SmoothQuant, observation 3; OutlierSuppressionPlus-Corrected, "concentration"]. IntactKV states this "is not the case for all outliers" [IntactKV, pp.1, 3]. Both are right about different populations, and KVSink's life-cycle account connects them: the massive activation is written by one FFN down-projection in an early layer, held in the residual stream across the middle layers in one or a few fixed channels at the sink tokens, and erased by an opposite-sign write near the end [KVSink, Sec. 3.1, p.5; Table 3 lists the channels]. So a token outlier *is* a channel outlier restricted to a few tokens, with a far larger magnitude. (The synthesis is mine; KVSink states the life cycle, not the reconciliation.)

There is a disagreement about *where* the massive values sit. DuQuant claims as new that they are at the FFN down-projection input and not only at block outputs as in the massive-activations and IntactKV papers [DuQuant, p.3 and "Contradictions", grep-level reading]. PrefixQuant reports upper outliers at down_proj inputs and block outputs and lower outliers in Q and K [PrefixQuant, Sec. 4.1]. KVSink reports that the down_proj-input outlier channels differ from the residual-stream channels [KVSink, Fig. 17, p.21]. These are compatible if the FFN intermediate is where the value is produced and the residual stream is where it is stored.

A consequence for averaged statistics: any method that locates outliers from activations averaged over samples or tokens will under-weight token outliers. The CalibrationOutliers analysis averages over sequences and concedes newer models "are not entirely immune to sporadic outlier activations" [CalibrationOutliers, Hidden assumptions; p.9]; DuQuant locates outliers from mean activations [DuQuant, note line on calibration].

### 9.2 Emergent with scale, or a by-product of training?

LLM.int8: outliers emerge at about 6.7B parameters as a phase shift in size, though smoothly in perplexity, and the paper argues perplexity is the driver [LLM-int8, Fig. 3, p.8]. CalibrationOutliers: a 35B model shows close to no naive-W8A8 degradation and only OPT-6.7B does, so outliers follow training recipe, not scale; the bfloat16-versus-FP16 explanation offered for OPT is explicitly a hypothesis [CalibrationOutliers, pp.6, 8]. OWQ adds that weak-column treatment helps well below 6.7B [OWQ, p.6]. LLM.int8's own Table 4 already shows outliers in every model from 117M up, with count and layer coverage growing [LLM-int8, Table 4, p.17].

What reconciles "modern models do not have the problem" with W4A4 collapsing on Llama-3-8B without a prefix (Section 6.6)? Three candidate readings, which the notes cannot separate:

1. Bit-width. CalibrationOutliers tests W8A8 and W4A16. By Section 2.1 the cost of a given range ratio grows by $4\times$ per bit removed, and the authors themselves expect degradation to return at lower-bit weight-and-activation settings [CalibrationOutliers, pp.5-6]. The collapses are all at A4.
2. Population. Its activation analysis averages over sequences and looks at attention output projections and the last FC layer [CalibrationOutliers, p.6], which is not where token outliers are measured (down_proj input, block output) [PrefixQuant, Sec. 4.1].
3. One-versus-five design. OPT-6.7B is the single "old" model, and age, architecture, tokenizer, data and precision are confounded [CalibrationOutliers, Hidden assumptions].

My reading is that channel outliers of the OPT kind have indeed weakened, and token outliers have not; no note tests this directly.

### 9.3 Preserve the outliers or clip them?

SmoothQuant uses max-abs with no clipping because outliers are considered important [SmoothQuant, Hidden assumptions], then clips the top 2% of tokens for GLM-130B [SmoothQuant, p.6]. OS+ squeezes outlier channels and adds token-wise clipping [OutlierSuppressionPlus-Corrected, p.17]. OmniQuant learns to clip heavily at low bits: for per-channel W3A16 the clipping scales are roughly normally distributed and "approximately half of the outliers are being clipped" [OmniQuant, Sec. A5, p.18]. OWQ shows clipping is catastrophic on the weak columns and beneficial elsewhere [OWQ, p.5]. MagR shrinks the step by $\rho<1$ at low bits [MagR, p.8]. The consistent reading: large values in a few *sensitive* coordinates must be represented; large values elsewhere are better clipped as bits fall. "Outlier" in the two halves of that sentence means different things, sensitivity and magnitude, and OWQ's Fig. 3 and Table 7 are the evidence that they differ [OWQ, Fig. 3; Table 7].

### 9.4 Does the scale need the weights?

SmoothQuant's rule uses both $a_j$ and $w_j$. AWQ uses activation magnitude only, $s=s_X^\alpha$ [AWQ, Eq. 5]. FPTQ argues weights are unnecessary in the activation smoothing scale and says this echoes AWQ [FPTQ-verified, p.5 and Sec. 6, grep-level reading]. QServe says that for block-output modules the factor should be determined mostly by weights ($\alpha$ near 0) [QServe, Fig. 9 discussion, grep-level reading]. OS+ uses only the activation side in $s_j$ but scores candidates with both sides quantized [OutlierSuppressionPlus-Corrected, Eq. 6, 8]. There is no single answer because the objective differs: weight-only, activation-only, or both, and at which site.

### 9.5 Is zero-point quantization better?

"Zeropoint is strictly better" holds before decomposition (13B C4: 13.94 against 19.08) and vanishes after it (12.45 for both) [LLM-int8, Table 1]. The advantage was one-sided outliers all along. OS+'s shift is the per-channel generalisation (Section 2.6). Atom then argues for symmetric quantization on kernel grounds, since zero-points add three cross terms [Atom-verified, p.3].

### 9.6 Column-structured or unstructured weight outliers?

OWQ: columns, selected by $H_{jj}\|E_{:,j}\|^2$. SpQR: unstructured beats rows and the column criterion per bit [SpQR, Figure 4; prose only]. SpQR also notes input-feature outliers correlate with row outliers of the previous layer's weights without a strict correspondence [SpQR, Sec. 2, p.3]. On the one model both report at similar bits (LLaMA-7B), the numbers in Section 6.4 are not decisive given different calibration and bit budgets. A structural point favours neither exclusively: SpQR's outliers are partly chosen as compensation sinks rather than as error-prone weights [SpQR, Sec. 4.1], and OWQ's weak columns are also deliberately used as compensation sinks [OWQ, p.4]. Part of what both formats buy is a place for GPTQ to put its error. (The parallel is my observation.)

### 9.7 Outliers, or range variance across channels?

RPTQ argues outliers are not the sole problem; range differences across channels are, and SmoothQuant "may not be effective" for high cross-channel range variance and "may also lead to issues with weight quantization" [RPTQ, Sec. 1 and 3.2, grep-level reading]. In RPTQ's own table SmoothQuant at W4A8 is better than RPTQ on OPT-30b, with RPTQ's advantage at A4 [RPTQ, Table 4, App. A.2, grep-level reading]. OmniQuant notes that after SmoothQuant outlier channels remain larger than regular ones [OmniQuant, Figure A2, pp.18-19].

### 9.8 Claims that do not survive their own tables

- OmniQuant "consistently outperforms": on OPT-66B W2A16g128 AWQ gives 14.54 against OmniQuant 30.84 (WikiText2) and GPTQ beats it at W4A16 [OmniQuant, Tables A20-A22].
- OWQ dominates grouping: not on LLaMA-7B perplexity at g128 (Section 6.4).
- SpQR "within 1%": LLaMA-65B WikiText2 is +1.1% and OPT-6.7B C4 +1.2% from rounded table values [SpQR, note's computation].
- AdpQ "consistently outperforms AWQ": ties or loses at 4-bit on 7B and loses on OPT C4 with more bits; its $10\times$/$100\times$ speed claims fail on 30B by its own Table 1 [AdpQ, Tables 1, 4, 6].
- MagR "surpassing all baselines" at INT2: QuIP is ahead on Llama-2-13B (10.09 against 11.14) [MagR, Table 3].
- IntactKV "consistent improvement": several regressions in its Table 2, and the quoted 1.05% gain over OmniQuant is AWQ+IntactKV against OmniQuant; OmniQuant+IntactKV against OmniQuant averages about 0.16 [IntactKV, Claims vs tables].
- KVSink: the three perplexity labels in one Figure 9 panel (5.8, 59.5, 169.0) are inconsistent with the stated "reduction of 163.2 ... increase of 2.5" as the note reads them [KVSink, Figure 9 note].
- PrefixQuant: the claimed 1.12 perplexity gain over DuQuant on Llama-3-8B is 0.88 from its Table 2; its Tables 2 and 14 disagree on several averages [PrefixQuant, Inconsistencies].

---

## 10. Findings buried in appendices

- **OS+ loses to its predecessor at INT8 per-channel on BERT-base** (83.6 against 84.0) [OutlierSuppressionPlus-Corrected, Table 7, p.15].
- **Summing per-layer losses instead of the attention-output loss costs 2.0 PIQA and 9.1 Winogrande** on OPT-66B INT6; learning $s$ directly with no threshold fails outright on LLMs [OutlierSuppressionPlus-Corrected, Table 4, p.8].
- **LLaMA W4A4 perplexity is non-monotone in model size under OS+** (14.17, 18.95, 22.61, 9.33 for 7B/13B/30B/65B) [OutlierSuppressionPlus-Corrected, Table 3].
- **LWC alone is worse than nothing on LLaMA-13B W4A4** (5.4e3 against 1.8e3) [OmniQuant, Table A3].
- **More calibration data can hurt OmniQuant at W4A4**: 256 samples is worse than 128 on both test sets (11.41 against 11.23; 14.90 against 14.61) [OmniQuant, Table A11]. The W3A16 column is flat from 16 samples.
- **Joint beats alternating optimisation of transform and clipping** (12.87 against 13.56 average perplexity) [OmniQuant, Table A8].
- **Block reconstruction buys output fidelity largely independently of weight error**: with LWC the weight $\ell_1$ error falls 5-30% while last-block output error falls 30-60% [OmniQuant, Table A13 and note's reading].
- **Key/query coupling of weak columns** [OWQ, Table 13] (Section 5).
- **OPT-13B anomaly**: OWQ 3.01 is worse than 3-bit GPTQ on PTB (17.00 against 16.40) and C4 (13.29 against 13.16); 3.1 bits fixes it; undiscussed [OWQ, Tables 9-10].
- **SpQR group-size grid**: $g_1$ dominates and perplexity is flat in $g_2$ for $g_1\ge8$; at $g_1=4$ a large $g_2$ hurts badly (3.581 to 4.23) [SpQR, Table 5, p.19]. Seed variance on 65B is tiny (3.75 ± 0.003) [SpQR, App. H].
- **SpQR's stored outliers are adjusted values**, and rightmost-column error accumulation disappears under shuffled order [SpQR, Sec. 4.1; App. A].
- **Int8 fine-tuning needs far more decomposition than inference**: at least the top 2% of dimensions against about 0.1% [LLM-int8, Tables 7-10, App. E-F; Table 7 column mapping partly inferred in the note].
- **Outliers are robust to rotary embeddings, embedding norm, residual scaling, initialisation and framework** [LLM-int8, Table 4 caption, p.17].
- **Pivot-token keys and values are smoother than others**, so the cached prefix can itself be quantized to 4 bits at about 0.05 perplexity cost [IntactKV, Tables 15-16; App. I].
- **Pivot positions are the same in Vicuna and the LLaMA it was fine-tuned from** [IntactKV, App. C.3].
- **Fine-tuning does not consistently improve zero-shot accuracy in PrefixQuant**: at W4A4KV4 the no-fine-tuning variant has higher average accuracy for Llama-2-7B O1 (67.06 against 66.74) [PrefixQuant, Table 14, p.17].
- **Prefix length is non-monotone for Mistral**: 3 tokens worse than 2 without fine-tuning; 1 token with fine-tuning (7.08) worse than without (6.12) [PrefixQuant, Table 9].
- **In the final layer, sink tokens' queries and values have unusually large norms**, the opposite of the suppression seen elsewhere [KVSink, App. E].
- **The sink penalty under static quantization is relatively largest at 4 bits and smallest at 2 bits** (per-token Key: 81.1% / 77.2% / 57.0% reduction from excluding sinks) [KVSink, Table 1, note's arithmetic].
- **MagR on LLaMA-1 is weaker than its Llama-2 headline**: loses to OmniQuant on LLaMA-1-7B W2A16 (19.98 against 15.47), W3A16 (6.86 against 6.49) and W4A16 (6.03 against 5.86) [MagR, Table 6]. MagR composes with QuIP and helps most at 2 bits (27.13 to 13.31) [MagR, Table 9].
- **AdpQ loses to AWQ on OPT C4 despite more bits** [AdpQ, Table 6].

---

## 11. Failed approaches and rejected submissions

### 11.1 Approaches the read papers show failing

| Approach | Failure recorded | Source |
|---|---|---|
| Per-token activation ranges against channel outliers | OPT-175B 31.7 against 71.6 FP16 | [SmoothQuant, Table 1] |
| ZeroQuant (group-wise W, per-token A) on OPT-175B, also with FP16 self-attention inputs | 35.8 avg; LAMBADA 0.0 | [SmoothQuant, Table 3 and footnote] |
| Outlier Suppression (LayerNorm $\gamma$ as scale) on LLMs | OPT-175B 36.0 avg; OPT-IML-30B LAMBADA 0.00% | [SmoothQuant, Tables 3, 5] |
| Weight equalisation / channel splitting | address weight outliers, not activation outliers | [SmoothQuant, p.9] |
| Zero-point alone at 13B | 13.94 against 12.45 | [LLM-int8, Table 1] |
| Range-balancing scale below 8 bits | Section 6.2 | [OutlierSuppressionPlus-Corrected, Table 2] |
| Learning $s$ directly, no threshold | "Fail" on OPT-66B; unstable | [OutlierSuppressionPlus-Corrected, Table 4, p.8] |
| PACT / LSQ under a moving weight distribution | worse than MinMax at W4A4 | [OmniQuant, Table A14] |
| Learnable transform at fc2 | conjectured unstable gradients from sparse post-nonlinearity features; excluded | [OmniQuant, pp.6, 15] |
| 4-bit Softmax output | 18.80 against 12.87 | [OmniQuant, Table A7] |
| Clipped range on plain GPTQ | 12.88 to 48.26 | [OWQ, p.5] |
| Magnitude-based column selection | OPT-6.7B 14.77, LLaMA-7B 10.12 against 11.23 / 6.64 | [OWQ, Table 7] |
| Weak columns without key/query pairing | 111.57 | [OWQ, Table 13] |
| Row or column outliers as the storage unit | slower perplexity reduction per bit | [SpQR, Figure 4, prose] |
| Off-the-shelf sparse kernels for outliers | slower than FP16 | [SpQR, Table 4] |
| Very small groups with 16-bit statistics | 3.84 at 3.67 bits against 3.74 at 3.63 with 3-bit statistics | [SpQR, Table 3] |
| Diagonal and learned transforms at W3A3 | SmoothQuant 2.7e4, OmniQuant 3.4e3 on LLaMA-7B | [Atom-verified, Table 2] |
| Static per-tensor activations without a prefix | 141.02 (W4A4KV4), 29.07 (W4A8KV4) | [PrefixQuant, Table 5] |
| Block-wise fine-tuning as a remedy for token outliers | 333.52 to 17.63 only | [PrefixQuant, Table 9] |
| Random or repeated-token prefix | 66.51 and 12.07 against 6.22 | [PrefixQuant, Table 10] |
| Preserve-first-N for sinks at non-initial positions | Llama-2-70B panel label 59.5 against FP16 5.8 (see inconsistency in 9.8) | [KVSink, Figure 9] |
| Static KV calibration with sinks included | Table in 2.1 | [KVSink, Table 1] |
| Data-free magnitude selection as a replacement for calibration | SpQR better in every perplexity cell | [AdpQ, Table 4] |

### 11.2 Rejected or withdrawn submissions

Everything in this subsection comes from review summaries. **Only the reviews, meta-reviews and decisions were read; the papers and rebuttals were not**, so nothing here judges whether the reviewers were right [rejected_papers/00, header; rejected_papers/01, header]. Scores are as they stood when pulled and may be post-rebuttal.

- **PrefixQuant**, ICLR 2025, scores 3, 3, 3, reject. Reasons given: overlap with CushionCache and QFeP; only tested at context length 2048; mechanism unclear to reviewers [rejected_papers/01, row 15]. For this chapter: the version read in the notes (arXiv v2, Jan 2025) contains an 8192-context table and a W8A8 comparison with QFeP and CushionCache [PrefixQuant, Tables 11, 13]; whether those were added in response to the reviews I cannot tell, since the rebuttal was not read. KVSink's bias decomposition (2025) is the mechanism the reviewers said was missing.
- **FPTQ**, ICLR 2024, scores 3, 3, 6, reject. Too close to SmoothQuant; no W4A8 SmoothQuant baseline to show the new scale formula is better; no real W4A8 kernel; 2-3 point MMLU drops; thresholds look heuristic [rejected_papers/00, item 2]. The FPTQ note independently records that no SmoothQuant W4A8 number supports the claim that SmoothQuant "performs poorly at W4A8" [FPTQ-verified, Contradictions, grep-level reading].
- **OSAQ (Outlier Self-Absorption)**, ICLR 2026, scores 4, 6, 6, 4, reject. No QuaRot/DuQuant/SpinQuant comparison; a "stable Hessian null space" assumption not quantified; incremental [rejected_papers/01, row 10]. The same unquantified assumption is the one I flag for MagR in Section 5.
- **Null Space Optimization**, ICLR 2026, scores 4, 6, 4, 6, reject. A per-output-channel scalar cannot represent a projection onto the input null space; gains of 1-3 points; depends heavily on calibration data [rejected_papers/00, item 3]. Related in idea to MagR's use of the near-kernel; MagR optimises the weights themselves, so that particular objection does not transfer, but the calibration-dependence objection does. (My inference.)
- **SINQ (Sinkhorn-normalised, calibration-free)**, ICLR 2026, scores 2, 4, 6, reject. Dual-axis scaling seen as an extension of AWQ/SmoothQuant/Hadamard ideas; no inference throughput [rejected_papers/01, row 7].
- **QuantEase**, ICLR 2024, scores 3, 3, 5, reject. Among the reasons: its outlier-aware variant has no latency numbers [rejected_papers/01, row 3]. Later venue claims in that file are from memory and unverified.
- **SliM-LLM** (ICLR 2025, reject; quantized Llama-2-7B ran slower than FP16) and **CVXQ** (ICLR 2025, all 3s; per-weight bit depths with no hardware story) [rejected_papers/01, rows 14, 5].

The recurring reason is the one this chapter's Section 7 documents for the accepted papers too: an outlier format or a W4A4/W4A8 claim without kernel-level latency. SpQR needed a custom kernel to beat FP16, LLM.int8 is slower than FP16 below 13B, and OmniQuant could not deploy W4A4. The accepted papers were not held to the bar the rejected ones failed. (My observation.) The batch-2 summary's caution applies: an ICLR rejection has been a weak signal about a method's later use [rejected_papers/01, "What stands out"].

---

## 12. Open problems

1. **Origin.** OS+'s authors state that the origin of the outliers and of their asymmetry is not understood [OutlierSuppressionPlus-Corrected, p.9]. LLM.int8 cites LayerNorm and token frequency only as related work [LLM-int8, p.9]. KVSink describes a write-hold-erase life cycle without a derivation and from two prompts [KVSink, Sec. 3.1; Limitations]. The bfloat16 hypothesis for OPT is untested [CalibrationOutliers, p.8].
2. **Do the "modern models are robust" findings extend below 4 bits and to activation quantization?** Untested by the paper that makes the claim [CalibrationOutliers, 2/3/4-bit section]. No note contains a controlled comparison of channel-outlier strength against token-outlier strength across model generations.
3. **The right objective for a diagonal transform.** Range product (SmoothQuant), layer output with both sides quantized (OS+), block output by SGD (OmniQuant). Table 6 of OS+ shows range balance is not output error, but no note relates the local optimum to end-to-end loss; OS+ is strictly local and OmniQuant does not measure whether block loss predicts perplexity [OutlierSuppressionPlus-Corrected, Cross-layer section; OmniQuant, Cross-layer section].
4. **Per-layer or per-site migration strength.** SmoothQuant's $\alpha$ is per model and drifts from 0.5 to 0.9 across families without explanation [SmoothQuant, Limitations]; QServe finds near 0 at output modules. A principled site-dependent rule is missing.
5. **Shifts in bias-free architectures.** OS+ drops the shift for LLaMA; whether the asymmetry can be handled without a bias (and what OmniQuant's shifting ablation on LLaMA actually does) is not answered in the notes.
6. **Isolating granularity from method at W4A4.** No note evaluates a diagonal transform under group-wise dynamic activation scales, or a mixed-precision format under per-tensor static scales, so the ranking in Section 6.3 confounds the two.
7. **Static versus dynamic activation ranges.** Static calibration is the identified distribution-shift weak point at 8 bits [SmoothQuant, p.6] and is rescued at 4 bits only by a prefix [PrefixQuant, Table 5]. What remains at o_proj, where lower outliers persist with the prefix, is undiscussed [PrefixQuant, appendix figures].
8. **Outlier identity under distribution shift.** Atom and OWQ fix outlier channels offline; dynamic scales cover magnitude shift but not identity shift [Atom-verified, Limitations]. LLM.int8 never tested whether a fixed input-independent set suffices [LLM-int8, open questions]. Indirect evidence that identity is stable: Mixtral experts can share one reorder index [Atom-verified, footnote 4, p.11, no numbers]; random-token calibration keeps most of SmoothRot's gain [SmoothRot, note line on calibration, grep-level reading].
9. **Sink tokens and the weight-PTQ Hessian.** The same massive-activation tokens enter $H=XX^\top$ for every layer in the stabilisation stage. Whether excluding them from weight calibration helps is posed as an open question in [KVSink, Limitations]; IntactKV's unexplained Llama-3-8B GPTQ result (51.69 to 13.08) may be a symptom, e.g. calibration segments lacking [BOS], but that is not examined [IntactKV, Limitations].
10. **How many sinks, and where.** No corpus-level statistics on non-initial sink frequency exist in the notes; KVSink's evidence is two prompts, PrefixQuant's is per-model frequency tables on an unspecified calibration set [KVSink, Limitations; PrefixQuant, Calibration setup]. Interaction with chat templates and system prompts that already occupy the first positions is untested [PrefixQuant, Limitations].
11. **Outliers versus compensation sinks.** How much of SpQR's and OWQ's gain is high-precision storage of sensitive weights, and how much is giving GPTQ a lossless place for its error? Neither paper separates the two.
12. **Per-layer budget for outlier formats.** OWQ distributes the budget uniformly and calls per-layer tuning prohibitively expensive [OWQ, p.12]; its Table 13 shows the allocation matters by two orders of magnitude in perplexity.
13. **Calibration overfitting of kernel-based methods.** MagR's freedom is the calibration near-kernel; the optimal $\lambda$ and the achievable reduction as functions of calibration token count are unmeasured [MagR, Limitations].
14. **Kernels.** Unstructured FP16 outliers fused with dense low-bit matmul [SpQR, Sec. 6]; W4A4/W6A6 for diagonal methods [OmniQuant, p.9]; AdpQ's index format [AdpQ, Limitations].
15. **Variance.** Almost none of the papers in this chapter report seeds or error bars: SmoothQuant, OS+, OmniQuant, MagR, PrefixQuant, IntactKV (no standard deviations), KVSink. Exceptions are OWQ (3 seeds) and SpQR (5 seeds on one configuration). Many claimed wins are 0.02-0.3 perplexity.

---

## 13. Sources

### Notes read in full and used

| Note | Read coverage as stated in the note |
|---|---|
| SmoothQuant | 13 of 13 pages; figures not readable from text (Fig. 7 and Fig. 10 values unavailable; Fig. 8-9 bar series inferred against Table 11) |
| OutlierSuppressionPlus-Corrected | all 18 pages incl. Appendices A-C; Fig. 3 (4-bit per-group OPT) has no recoverable numbers; tables reconstructed by position; Table 9 Avg row ambiguous. Preferred over OutlierSuppressionPlus.md per instructions |
| OmniQuant | all 25 pages incl. Appendix A1-A8; plotted content of Figures 1(b,c), 3, 4, A1-A6 not readable |
| LLM-int8 | all 20 pages incl. Appendices A-F; figures are captions only; Table 7 column mapping partly inferred; Eq. 2 reproduced as extracted |
| SpQR | all 26 pages from a pypdf extraction; figures not viewed; Eq. 2-4 and parts of Alg. 1 reconstructed; one Table 2 cell ambiguous |
| OWQ | all 13 pages; Figures 2-3 no recoverable data; bar-to-label pairing in Figures 4-5 ambiguous |
| PrefixQuant | all 23 pages incl. Appendices A-H; figures as captions and surviving annotations only; two table rows with missing cells |
| IntactKV | all 26 pages; figures not inspected; duplicated tables cross-checked |
| KVSink | all 27 pages; Figure 9 curves and all heatmaps not readable; Table 4 cell mapping inferred |
| CalibrationOutliers | all 21 pages of text; **the paper has no tables, so no numeric results could be read**; Appendices D-E are figure-only |
| MagR | all 16 pages; Figures 1-2 captions only; tables reassembled by column order, not checked against the rendered PDF |
| AdpQ | all 13 pages; equations reconstructed from line-broken extraction; nothing [FROM MEMORY] |
| rejected_papers/00-quick-review-summaries | reviews, meta-reviews, decisions only; papers and rebuttals not read |
| rejected_papers/01-quick-review-summaries-batch2 | rating, confidence, first ~450 characters of weaknesses, first ~650 of meta-review, decision; papers and rebuttals not read; "later published" claims from memory |

### Notes read in part

| Note | Part read | Coverage as stated in the note |
|---|---|---|
| AWQ | first 75 lines (identity, coverage, mathematics, algorithm) | pages 1-11 read in full, references skimmed; no appendix in this version; figure values not attributable |
| Atom-verified | first 160 lines (mathematics, algorithm, Tables 1-4) plus matching lines | all 14 pages; no appendix; curve values not recoverable; Tables 1-2 reconstructed |
| QuaRot | first 140 lines (problem, mathematics, calibration, Table 1) plus matching lines | all 21 pages incl. appendices A.1-A.10; some figures via captions only |

### Notes used at grep level only (matching lines, not the full note; their read-coverage statements were not consulted)

DuQuant, FPTQ-verified, KVQuant, QServe, RPTQ, SmoothRot, SpinQuant, ResQ, LLM-QAT-verified, ZeroQuant-V2-verified. Each use is marked "grep-level reading" in the text and should be re-checked against the full note before the chapter is finalised.

### Notes deliberately not cited as their nominal paper

- **SqueezeLLM.md**: the note records that the PDF under that name was QLoRA, not SqueezeLLM. SqueezeLLM numbers in this chapter are only those quoted by OmniQuant's Table A15.
- **OutlierSuppressionPlus.md**: superseded by the Corrected note; not used.

### Flags carried over from the notes

- [FROM MEMORY] in SmoothQuant: weight max taken across layers sharing an input in the released code.
- [FROM MEMORY] in OS+: venue (EMNLP 2023) and the earlier "optimal" title wording.
- [FROM MEMORY] in OmniQuant: straight-through rounding in the released code.
- [FROM MEMORY] in LLM.int8: interpretation of Eq. 2; how FP16 weights for data-dependent outlier sets are kept in the released implementation; cross-depth correlation reading.
- [FROM MEMORY] in SpQR: NeurIPS 2023 venue; the $jj$ subscript in Eq. 2; trailing-update indices in Alg. 1; 128 x 2048 calibration in released code; whether calibration inputs pass through already-quantized blocks.
- [FROM MEMORY] in CalibrationOutliers: the absmax formula (not printed in the PDF; not reproduced here).
- [FROM MEMORY] in IntactKV: Findings of ACL 2024 venue.
- [FROM MEMORY] in MagR: GPTQ-repository default calibration (128 C4 segments of 2048 tokens); the remark that diagonal scales are normally fused.
- [FROM MEMORY] in KVSink: IntactKV as the weight-quantization counterpart.

### Material in this chapter that is not in any note

Labelled in place as "my derivation", "my inference", "my observation" or "my synthesis": the SQNR scaling in 2.1; the Hessian-reshaping view $D^{-1}HD^{-1}$ in 2.4 and the AWQ/OWQ unification; the range-product optimality of $\alpha=\tfrac12$ in 2.5; the Schur-complement relation between SpQR's and OWQ's scores in 2.9; the identification of Atom's selection statistic with $H_{jj}$ in 2.8; the reconciliation of channel and token outliers in 9.1; the three readings in 9.2; the compensation-sink parallel in 9.6; the cross-source inferences in 6.3; the remarks on review standards in 11.2.
