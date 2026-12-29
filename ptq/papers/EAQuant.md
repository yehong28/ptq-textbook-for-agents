# EAQuant: Enhancing Post-Training Quantization for MoE Models via Expert-Aware Optimization

- **Title check (p.1)**: the title printed on page 1 is exactly the one above. It matches the paper named in the task and the filename.
- **PDF**: `ptq/inbox/pdf/EAQuant.pdf`, 16 pages.
- **Authors (p.1)**: Zhongqian Fu*, Tianyi Zhao*, Ning Ding, Xianzhi Yu, Xiaosong Li, Yehui Tang, Yunhe Wang (* equal contribution; correspondence to Yehui Tang and Yunhe Wang).
- **Affiliations (p.1)**: 1 Huawei Noah's Ark Lab (all seven authors); 2 Beihang University (Tianyi Zhao, second affiliation).
- **Venue / status (p.1)**: footer marks it as a preprint dated February 3, 2026. No venue is named. [Mine: the two-column layout and the "Impact Statement" section on p.9 follow the ICML style file (that resemblance is FROM MEMORY); the PDF does not say it was submitted anywhere.]
- **arXiv stamp (p.1)**: arXiv:2506.13329v3 [cs.CL], 1 Feb 2026. Earlier versions were not read.
- **Code (p.1)**: https://github.com/darren-fzq1/EAQuant (not opened; nothing below comes from the repository).

## Read coverage

- 16 pages (count confirmed against the PDF). Read in full: pp.1-8 (Secs. 1-4 and "Limitation and Future Work"), p.9 (Impact Statement), pp.11-16 (Appendix A related work; Appendix B extra experiments with Eq. 13 and Tables 8-12; Appendix C Figures 4-7). References on pp.9-10 skimmed.
- How: prose from the page-marked text; every page also viewed as rendered PDF through the six 3-page chunks; pp.2-6, 8, 15 and 16 re-rendered at higher resolution and cropped to check Eqs. 1-12, the check-mark columns of Table 2, Tables 6-7 and the labels of Figures 1-7.
- Recovered from figures: the bar values printed in Fig. 2(a) (p.2); legends and axis labels of Figs. 2(b), 2(c), 5, 6, 7; axis tick ranges of Figs. 1 and 4. [Verification] Also the two column titles of Fig. 5 and every bar height in it: its six panels are embedded images with an integer y-axis and a layer:channel label under each bar, so the heights were measured on the images (each layer's bars sum to the expert count, which checks the reading).
- Not recoverable exactly: the curve and surface values in Figs. 1, 2(b), 2(c), 4, 6, 7. No values are printed there, so statements about these figures are visual readings. [Verification] The few numbers quoted below for Figs. 6 and 7 are estimates against the gridlines of the embedded images and are labelled as estimates.
- Extraction caveats: the text layer drops the bar on $\bar s$ in Eqs. 3-8 and the column positions of the check marks in Table 2 (both recovered from the render). On p.2 the text layer also contains panel titles and a caption fragment for Mixtral and DeepSeek panels that are not visible on the rendered page (clipped parts of the figure graphic); I ignored them.
- Every table was re-typed; those with averages or deltas were checked arithmetically (five-task means, printed deltas, all 64 rows of Table 12, Table 6 against Table 12). Mismatches are listed under "Internal inconsistencies".
- Tags: [FROM MEMORY] = not in the PDF. [Mine] = my derivation, arithmetic or judgement. Cross-checks against other PDFs in this project's inbox are labelled as such. [Verification] = added or changed by the independent fact-check.
- [Verification] The fact-check re-read all 16 pages from the same sources (page-marked text and the six rendered chunks), extracted the embedded figure images of pp.2, 15 and 16 at native resolution, compared every table cell with the text layer by script, and re-ran the cross-checks against the other local PDFs and notes. Corrections and additions are listed in the Verification log at the end.

## Core problem

Low-bit weight-and-activation PTQ (W4A4 down to W2A4) of Mixture-of-Experts LLMs. An MoE layer has $n$ expert FFNs and a linear router that sends each token to its top-$k$ experts (Eq. 1, p.3). The paper names three things that go wrong when a dense-model PTQ method is applied as is (p.1; Sec. 2.1, p.3):

1. **Outlier channels at the MoE-layer input.** SmoothQuant-style scaling wants one scale vector per expert, but the single normalization layer in front of the MoE layer can absorb only one vector. Per-expert vectors would have to be applied at run time after routing, at $O(kd)$ per token (p.4). Treating all experts as one concatenated layer avoids that but uses global-maximum statistics and ignores differences between experts (p.1).
2. **Router sensitivity.** Small perturbations of the gate logits change the top-$k$ set, misrouting tokens (p.1, p.3, Fig. 2(b)).
3. **Calibration imbalance.** Expert usage is long-tailed, so rarely selected experts see few calibration tokens and their quantization parameters are poorly estimated (p.1, p.3, Fig. 2(c)).

What fails in numbers, from the authors' own DuQuant runs on MoE models (Table 1, p.6): W4A4 costs 3.5 to 3.6 average accuracy points (66.69 vs 70.28, 65.87 vs 69.44, 73.06 vs 76.58), and W2A4 pushes WikiText2 perplexity to 8279.52, 10006.75 and 7626.38.

The related-work appendix (A.3, p.11) positions earlier MoE quantization work (MC-MoE, MoEQuant, MoQE, QuantMoE-Bench, MoQa) as leaving two things unexplored: the channel structure of activation outliers and router sensitivity. The main text adds that this literature mostly quantizes weights only (p.3).

Claimed fix: three components (p.2; Fig. 3, p.4), implemented in an adaptation of the DuQuant repository (p.5): Expert-Aware Smoothing Aggregation (EA-SA), one aggregated smoothing vector shared by router and experts and folded into the preceding RMSNorm; Expert-Aware Routing Consistency Alignment (EA-RCA), router quantization parameters calibrated with logit MSE plus a top-restricted KL term; Expert-Aware Calibration Data Balance (EA-CDB), extra calibration batches until every expert has enough routed tokens.

Evidence offered for the premises:
- **Fig. 2(a) (p.2)**, number of experts in a layer whose top-1 activation channel is a given channel (the axis meaning is taken from Fig. 5, p.15, whose y-axis is labelled Top-1 Expert Selection Count). OLMoE layer 0: channel 121 for 60 experts, channel 8 for 4. OLMoE layer 6: channel 1573 for 31, 137 for 21, 505 for 12. DeepSeek-MoE layer 9: 1114 for 30, 862 for 19, 1521 for 7, further bars elided. DeepSeek-MoE layer 26: 862 for 23, 1786 for 19, 172 for 7, further bars elided. Mixtral-8x7B layer 3: 3398 for 6, 3150 for 2; layers 17, 28, 31: one channel (3398, 1125, 2078) for all 8. [Mine: the OLMoE bars sum to 64 and the Mixtral bars to 8, consistent with a count over experts.]
- **Fig. 5 (p.15)** [Verification; bar heights measured on the embedded figure images, so they are exact integers]. Two columns of panels titled All Tokens (≈ 32K) and Part Tokens (= 256), one row per model, every MoE layer on the x-axis with a layer:channel label under each bar (sorted by count within a layer); y-axis Top-1 Expert Selection Count (Top-1 Activation). The Fig. 2(a) values are the All Tokens bars of the selected layers. Per layer the bars sum to 64 (OLMoE, 16 layers), 8 (Mixtral-8x7B, 32 layers) and 65 (DeepSeek-MoE, layers 1 to 27; layer 0 has a single bar of height 1) [FROM MEMORY: DeepSeek-MoE-16B keeps a dense FFN in its first layer and has 64 routed experts plus shared experts elsewhere; a shared-expert module counted once would give 65]. What the All Tokens column shows over all layers:
  - OLMoE: the most common top-1 channel is shared by 60, 48 and 41 of 64 experts in layers 0, 1 and 15, and by 18 to 31 of 64 in layers 2 to 14. A layer has 2 to 9 distinct top-1 channels.
  - Mixtral-8x7B: all 8 experts share one top-1 channel in 4 of 32 layers (17, 28, 29, 31). Elsewhere the most common channel covers 3 to 7 experts; a layer has 1 to 4 distinct top-1 channels.
  - DeepSeek-MoE: the most common channel covers 14 (layer 15) to 46 (layer 2) of 65 and exceeds half in 5 of 27 layers (1, 2, 4, 7, 27); a layer has 5 to 12 distinct top-1 channels. Layers 9 and 26, the ones in Fig. 2(a), have 30 and 23.
  - Sample dependence: with 256 tokens the concentration is weaker. Mixtral layer 17 gives channel 1641 for 6 experts and 3398 for 1 (3398 for all 8 with all tokens); layer 31 gives 2078 for 5 of 8 (8 of 8 with all tokens). DeepSeek-MoE layers 1 and 2 give 23 and 17 of 65 (42 and 46 with all tokens). OLMoE layer 6 gives 137 for 25 and 1573 for 24 (1573 for 31 and 137 for 21 with all tokens).
  - Reading [Mine]: the weaker claim holds in every layer. The top-1 channels of all experts of a layer fall into at most a dozen channels (counts above) out of roughly 2,000 (OLMoE, DeepSeek-MoE) or 4,000 (Mixtral), going by the channel axes of Fig. 4, and the same indices persist over many consecutive layers (OLMoE 1573 in layers 1 to 11 and 505 in layers 1 to 14; DeepSeek-MoE 862 in every layer from 1 to 27; Mixtral 3398 in layers 2 to 26). The stronger picture that Fig. 2(a) suggests, one channel dominating nearly all experts, holds in a minority of OLMoE and DeepSeek-MoE layers: Fig. 2(a) shows OLMoE's most concentrated layer (0) and the most concentrated of its middle layers (6), and three of Mixtral's four unanimous layers. The dependence on sample size says the top-1 channel is set by a few extreme tokens that reach most experts only in a large sample.
- **Figs. 1 and 4 (pp.2, 15)**: 3-D surfaces of activation magnitude over channel and token for selected experts. Vertical-axis ticks top out at 4 to 7 on the OLMoE panels, 4 to 12 on DeepSeek-MoE and 15 to 70 on Mixtral-8x7B. No values printed. [Verification] The token axis runs to about 250 in every panel, so each surface covers roughly the 256 tokens named in Fig. 5's Part Tokens column; the channel axis runs to about 2,000 for OLMoE and DeepSeek-MoE and about 4,000 for Mixtral-8x7B.
- **Figs. 2(b) and 6 (pp.2, 16)**: y-axis labelled sampled token difference, x-axis expert index, legend entries diff_Rw16a16_Rw8a8, diff_Rw16a16_Rw4a4, diff_Rw16a16_Rw3a3. I read these as the per-expert change in routed-token counts between an FP16 router and routers at W8A8, W4A4, W3A3. Visual reading: for OLMoE and DeepSeek-MoE the W8A8 curve stays near zero while the W4A4 and W3A3 curves spike on a subset of experts; for Mixtral-8x7B the three curves are of the same order and the W4A4 curve lies above the W3A3 curve at experts 4 and 5. Layer, token count and whether the rest of the model is quantized are not stated. [Verification] Fig. 2(b) is the OLMoE panel of Fig. 6 (the same image). Estimates against the gridlines: the W8A8 curve stays below about 30 on OLMoE and below about 60 on DeepSeek-MoE, where the W3A3 curve peaks above 550 and near 1,170. On Mixtral-8x7B the W8A8 curve is not near zero: about 510 at expert 4 and 330 at expert 5, against peaks of about 630 (W4A4, expert 4) and 570 (W3A3, expert 2). Summed over the eight experts the three curves come to roughly 1,040 (W8A8), 1,410 (W4A4) and 1,400 (W3A3). The statement on p.3 that lower bit-widths amplify the disparities describes the OLMoE and DeepSeek-MoE panels, not the Mixtral one.
- **Figs. 2(c) and 7 (pp.2, 16)**: tokens per expert for WikiText2 and C4 samples; Fig. 2(c) is the first MoE layer of OLMoE-7B (p.3). Visual reading: a few experts receive most tokens, many sit near zero, and the two corpora load partly different experts. [Verification] Fig. 2(c) shows the same curves as the OLMoE panel of Fig. 7. Estimates against the gridlines: in the OLMoE panel the tallest peaks (experts 6 and 57, both corpora) reach about 4,100; in the Mixtral-8x7B panel each curve sums to roughly 8,200 over the eight experts, with expert 0 at zero for both corpora and experts 6 and 7 at zero for C4. Both readings fit a sample of about 4,096 tokens per corpus with each token counted once per selected expert (4,096 x 2 = 8,192 for Mixtral) [Mine]. The paper states neither the sample size nor the layer of the DeepSeek-MoE and Mixtral panels.

[Mine] All experts of a layer read the same normalized residual vector, only on different token subsets, so shared outlier channels are what one would expect; the repeated indices across layers (862 in DeepSeek-MoE layers 9 and 26, 3398 in Mixtral layers 3 and 17, Fig. 2(a)) point to residual-stream channels rather than anything expert-specific.

## Mathematics

The paper has no theorem and no proof. The formal content is Eqs. 1-13. Row-vector convention: a layer computes $\mathbf{x}\mathbf{W}$ and $\mathbf{W}^{gate}\in\mathbb{R}^{d\times n}$ (p.4), so an input channel $j$ is a row of $\mathbf{W}$.

### MoE layer (Eq. 1, p.3)

$$\mathbf{y}=\sum_{i\in\mathcal{T}}p^{i}(\mathbf{x})\,E^{i}(\mathbf{x})$$

$\mathbf{x}\in\mathbb{R}^{d}$ is a token vector, $E^i$ the $i$-th of $n$ experts, $p^i$ the gate value, $\mathcal{T}$ the index set of the top-$k$ gate values.

### Smoothing scale, dense and per expert (p.3)

Dense SmoothQuant scale (inline, p.3): $s_j=\max(|\mathbf{x}_j|)^{\alpha}/\max(|\mathbf{W}_j|)^{1-\alpha}$, applied as $\tilde{\mathbf{x}}=\mathbf{x}\cdot\mathrm{diag}^{-1}(s)$ and merged into the preceding normalization layer.

Per expert (Eq. 2, p.3):

$$s^{i}_{j}=\frac{\max(|\mathbf{x}^{i}_{j}|)^{\alpha}}{\max(|\mathbf{W}^{i}_{j}|)^{1-\alpha}}\qquad\forall j\in\{1,2,\dots,d\}$$

$\mathbf{W}^i$ is the first weight matrix of expert $i$ and $\mathbf{x}^i$ the inputs routed to it. The migration strength $\alpha$ is never given a value.

Equivalence (inline, p.4): $\mathbf{x}^{i}\mathbf{W}^{i}=(\mathbf{x}^{i}\,\mathrm{diag}^{-1}(s^{i}))\cdot(\mathrm{diag}(s^{i})\mathbf{W}^{i})$. The activation-side factor would have to be applied after expert selection, $O(kd)$ per token, because the preceding RMSNorm or LayerNorm can absorb one vector only (p.4).

### Unified vector (Eqs. 3-8, p.4)

Requirement (Eq. 3), aggregation (Eq. 4) and consequence (Eq. 5):

$$\bar s_j\gtrsim\max_{i\in[1,n]}(s^{i}_{j})\quad\forall j,\qquad \bar s_j=\mathbb{A}_{i\in[1,n]}(s^{i}_{j}),\qquad \bar s_j\gtrsim s^{i}_{j}\ \Rightarrow\ \mathrm{diag}^{-1}(\bar s)\preceq\mathrm{diag}^{-1}(s^{i})$$

$\mathbb{A}$ is a channel-wise aggregation operator, with maximum given as the example; $\preceq$ is element-wise.

Router scale (inline, p.4) and the joint rule (Eq. 6):

$$s^{gate}_j=\frac{\max(|\mathbf{x}_j|)^{\alpha}}{\max(|\mathbf{W}^{gate}_j|)^{1-\alpha}},\qquad
\bar s_j=\max\!\left(\underbrace{\mathbb{A}_{i\in[1,n]}\!\left(\frac{\max(|\mathbf{x}^{i}_{j}|)^{\alpha}}{\max(|\mathbf{W}^{i}_{j}|)^{1-\alpha}}\right)}_{\text{expert requirements}},\ \underbrace{\frac{\max(|\mathbf{x}_{j}|)^{\alpha}}{\max(|\mathbf{W}^{gate}_{j}|)^{1-\alpha}}}_{\text{router requirement}}\right)$$

The text states that this gives $\bar s_j\ge\max(s^{gate}_j,\{s^i_j\}_{i=1}^{n})$ (p.4).

Function preservation (Eq. 7) and fusion into the norm (Eq. 8):

$$\tilde{\mathbf{x}}\tilde{\mathbf{W}}^{gate}=(\mathbf{x}\,\mathrm{diag}^{-1}(\bar s))(\mathrm{diag}(\bar s)\mathbf{W}^{gate})=\mathbf{x}\mathbf{W}^{gate},\qquad
\tilde{\mathbf{x}}^{i}\tilde{\mathbf{W}}^{i}=(\mathbf{x}^{i}\,\mathrm{diag}^{-1}(\bar s))(\mathrm{diag}(\bar s)\mathbf{W}^{i})=\mathbf{x}^{i}\mathbf{W}^{i}$$

$$\tilde{\mathbf{x}}=\mathrm{RMSNorm}'(\mathbf{x})=\frac{\gamma\oslash\bar s}{\sqrt{\frac1d\sum_{j=1}^{d}\mathbf{x}_j^{2}}}\odot\mathbf{x}$$

Table 3 (p.7) evaluates three operators named maximum, expert_frequency and router_logits. None has a formula of its own: Eq. 4 names the maximum as the example of $\mathbb{A}$ (with Eq. 3 that reads as $\max_i s^i_j$), and p.7 describes each of the three in one clause (max-scaling across weights; weighting by activation frequency; using routing probabilities). [Verification] The p.7 clause for the maximum speaks of weights, not of per-expert scale values, so the text does not settle whether the implemented operator is Eq. 4 or a maximum over the experts' weights, which would be the concatenation rule of item 4 below.

Steps the paper skips [Mine]:

1. **Fusion.** RMSNorm outputs $\gamma_j\mathbf{x}_j/\mathrm{RMS}(\mathbf{x})$ on channel $j$; dividing that channel by $\bar s_j$ is the same as replacing $\gamma_j$ by $\gamma_j/\bar s_j$, which is Eq. 8. It is exact only if nothing but the router and the experts' input-side matrices reads this norm output, which holds in a pre-norm block because the residual path bypasses the norm. Eq. 8 reuses $\mathbf{x}$ for the pre-norm stream while Eqs. 1-7 use it for the post-norm MoE input.
2. **What a max over experts sees.** Let $a_j$ be the largest $|x_{t,j}|$ over all calibration tokens, $a^{i}_{j}$ the same over the tokens routed to expert $i$, $w^{i}_{j}=\max|\mathbf{W}^{i}_{j}|$, $g_j=\max|\mathbf{W}^{gate}_j|$. Every token goes to $k\ge1$ experts, so the routed sets cover all tokens and $\max_i a^{i}_{j}=a_j$.
3. **The guarantee is one-sided.** After unified scaling, expert $i$ has activation range $a^{i}_{j}/\bar s_j\le a^{i}_{j}/s^{i}_{j}=(a^{i}_{j}w^{i}_{j})^{1-\alpha}$ and weight-row range $\bar s_jw^{i}_{j}\ge s^{i}_{j}w^{i}_{j}=(a^{i}_{j}w^{i}_{j})^{\alpha}$; the product $a^{i}_{j}w^{i}_{j}$ is unchanged. Eq. 5 is therefore a statement about activations only. Every expert with $s^{i}_{j}<\bar s_j$ has that weight row over-scaled by $\bar s_j/s^{i}_{j}>1$ relative to its own SmoothQuant balance point. The paper does not discuss this weight-side cost.
4. **Relation to the concatenation baseline.** The paper gives no formula for the baseline it criticises on p.1. Written the SmoothQuant way (one weight maximum over all layers that share the input) it is $s^{cat}_j=a_j^{\alpha}/(\max_i w^{i}_{j})^{1-\alpha}$. If $i^\star$ is an expert that received the token attaining $a_j$, then $s^{i^\star}_{j}=a_j^{\alpha}/(w^{i^\star}_{j})^{1-\alpha}\ge s^{cat}_j$, so $\bar s_j\ge\max_i s^{i}_{j}\ge s^{cat}_j$. With $\mathbb{A}=\max$, EA-SA always moves at least as much range into the weights as concatenation does: of the two, concatenation is the weight-friendlier choice and max aggregation the activation-friendlier one.
5. **The inequality needs the max.** Eqs. 3 and 5 and the sentence after Eq. 6 hold for $\mathbb{A}=\max$ or any operator that dominates it. If the two other operators of Table 3 are weighted averages, $\mathbb{A}_i(s^{i}_{j})\le\max_i s^{i}_{j}$ and Eq. 3 fails in general as a strict inequality. [Verification] The paper writes Eqs. 3 and 5 with $\gtrsim$, which leaves room for that; its only strict statement is the $\ge$ in the sentence after Eq. 6, and that one does need the maximum or a binding router term (item 6). They match or beat the maximum on two of three models (Table 3), so the inequality is not what drives the results.
6. **When the router term binds.** $s^{gate}_j\ge s^{i}_{j}$ whenever $g_j\le w^{i}_{j}$, because $a_j\ge a^{i}_{j}$. If router rows are smaller than expert rows on a channel, $\bar s_j$ is set by the router alone and the choice of $\mathbb{A}$ is irrelevant there. No statistic on which term of Eq. 6 is binding is reported.
7. **Printed slip (p.4).** The transformed weight is written once as $\mathbf{W}^{i}\mathrm{diag}(s^{i})$ and, in the same sentence, as $\mathrm{diag}(s^{i})\mathbf{W}^{i}$. Only the second is dimensionally right for $\mathbf{x}\mathbf{W}$ with $\mathrm{diag}(s^i)\in\mathbb{R}^{d\times d}$.
8. [FROM MEMORY] The experts of these models are gated FFNs with two input-side matrices (gate and up projections). The paper speaks of a single first weight matrix and does not say whether both are included in $\max|\mathbf{W}^{i}_{j}|$.

### Router alignment (Eqs. 9-13, pp.5, 12)

Uniform quantizer (Eq. 9, p.5), with scale $\Delta$ and zero point $z$ to be calibrated:

$$\mathcal{Q}(\mathbf{W})=\mathrm{clip}\!\left(\mathrm{round}\!\left(\frac{\mathbf{W}}{\Delta}\right)+z,\ q_{\min},\ q_{\max}\right)$$

Objective (Eq. 10, p.5), $\theta$ = quantization parameters of $\mathbf{W}^{gate}$ such as scale and zero point:

$$\min_{\theta}\ \underbrace{\mathbb{E}_{\tilde{\mathbf{x}}}\!\left[\left\|\tilde{\mathbf{x}}\tilde{\mathbf{W}}^{gate}-\tilde{\mathbf{x}}\mathcal{Q}(\tilde{\mathbf{W}}^{gate})\right\|_2^{2}\right]}_{\text{logit MSE}}+\underbrace{\mathbb{E}_{\tilde{\mathbf{x}}}\!\left[D_{\text{KL-Top}}(p_{fp}\,\|\,p_{quant})\right]}_{\text{routing KL divergence}}$$

$$p_{fp}=\mathrm{softmax}(\tilde{\mathbf{x}}\tilde{\mathbf{W}}^{gate})\ \ (\text{Eq. 11}),\qquad p_{quant}=\mathrm{softmax}(\tilde{\mathbf{x}}\mathcal{Q}(\tilde{\mathbf{W}}^{gate}))\ \ (\text{Eq. 12})$$

KL-Top is credited to Hu et al. 2025b (OSTQuant in the reference list, p.9). For each token it covers the top-$k$ experts plus the $\alpha(n-k)$ experts ranked right after them, $\alpha\in[0,1]$ (p.5). Number of experts in the KL term (Eq. 13, p.12):

$$m=k+\lfloor\alpha\times(n-k)\rfloor$$

$\alpha=0$ keeps only the top-$k$ ($k=8$ for OLMoE-7B, p.12); $\alpha=1$ keeps all experts.

Steps the paper skips [Mine]:

1. Eq. 9 returns integer codes, yet Eq. 10 uses $\tilde{\mathbf{x}}\mathcal{Q}(\tilde{\mathbf{W}}^{gate})$ as logits, so $\mathcal{Q}$ there must mean quantize then dequantize, $\Delta(\mathcal{Q}(\mathbf{W})-z)$.
2. The two terms are added with no weight. The MSE sums $n$ squared logit errors and the KL is a divergence in nats, so the balance between them is implicit.
3. $D_{\text{KL-Top}}$ is never written out. A reading consistent with p.5: with $S$ the $m$ experts of largest FP gate value, $D_{\text{KL-Top}}=\sum_{i\in S}p^{i}_{fp}\log(p^{i}_{fp}/p^{i}_{quant})$. Not stated: whether probabilities are renormalised over $S$, and whether $S$ comes from the FP or the quantized ranking. [FROM MEMORY] In OSTQuant the KL-Top loss restricts the KL between FP and quantized output distributions to the highest-probability vocabulary entries; here the same idea is moved from the vocabulary to the expert set.
4. **Margin condition for unchanged routing.** Let $\ell$ be the FP logits, $\hat\ell=\ell+\delta$ the quantized ones, and $\mu=\ell_{(k)}-\ell_{(k+1)}$ the gap between the $k$-th and $(k+1)$-th largest FP logits. For $i$ inside and $j$ outside the FP top-$k$, $\hat\ell_i-\hat\ell_j\ge\mu-2\max_u|\delta_u|$. So $\max_u|\delta_u|<\mu/2$ is sufficient for an identical top-$k$ set. The MSE term controls $\|\delta\|_2\ge\|\delta\|_\infty$, a sufficient but loose handle on this.
5. **What $\alpha=0$ can and cannot see.** With $\alpha=0$ the KL term covers only the selected experts. If it is renormalised over that subset it constrains the mixing weights $p^i$ of Eq. 1 among selected experts and is blind to the $k$ versus $k+1$ boundary, which is the only thing that decides selection. The paper's reading that $\alpha=0$ protects routing decision boundaries (p.12) therefore depends on the unstated normalisation.
6. For OLMoE-7B ($n=64$ from Table 12, $k=8$): $\alpha=0,0.25,0.5,0.75,1$ gives $m=8,22,36,50,64$.
7. $\alpha$ is used for two unrelated quantities, the migration strength (Eqs. 2, 6) and the KL-Top ratio (p.5, Eq. 13).
8. Not specified: how Eq. 10 is solved (optimizer, steps, learning rate, initialisation), and whether $\tilde{\mathbf{x}}$ is taken from the FP or the already-quantized prefix of the network.

### Calibration balance (Sec. 2.4, p.5; no numbered equation)

Base set $\mathcal{D}_{base}$: 128 sequences of length 4096 from WikiText2, $N=128\times4096$ tokens. Expected activation level per expert: $r\,\frac{kN}{n}$, with magnification ratio $r$ (example value 2.0). Experts whose routed-token count is below that level trigger sampling of new batches from the training set into $\mathcal{D}_{expert}$ until all of them exceed it. Expert weights are then calibrated on $\mathcal{D}_{base}\cup\mathcal{D}_{expert}$; non-expert parts (QKV, gating network) use $\mathcal{D}_{base}$ only.

Arithmetic the paper does not do [Mine]:

- $N=524{,}288$ tokens. OLMoE-7B ($n=64$, $k=8$): mean count $kN/n=65{,}536$; thresholds 65,536 / 131,072 / 262,144 / 524,288 for $r=1,2,4,8$. Mixtral-8x7B (8 experts per Fig. 6, two active per layer per p.11): mean 131,072; threshold 262,144 at $r=2$.
- Counts sum to $k(N+N_{extra})$ and each must reach $r\,kN/n$, so $N_{extra}\ge(r-1)N$. At $r=2$ the expert calibration set is at least twice the base set, with equality only under perfectly uniform routing.
- An expert that is selected for a fraction $f$ of tokens (uniform routing gives $f=k/n$) needs about $rN\,(k/n)/f$ tokens in total. At one tenth of the uniform share and $r=2$ that is $20N$, i.e. 2,560 sequences of 4096 tokens.
- No cap or stopping fallback is stated for experts that are almost never selected, although Fig. 2(c) shows experts visually near zero. Fig. 3 draws per-expert caches with a stop marker on a full cache, which suggests caching stops for experts that reached the level; the text does not say so.
- WikiText2's training split is only a few million tokens [FROM MEMORY], so $r=8$ on OLMoE (at least $8N$, about 4.2M tokens) cannot be met without re-drawing overlapping windows. That fits the paper's own word for the procedure, oversampling (p.5).

## Algorithm

There is no algorithm box. Reconstructed from Secs. 2.2-2.4 and Fig. 3 (pp.3-5); lines marked ? are not stated in the paper.

```
input: FP MoE model, WikiText2, bits (W, A), router bits (W8A8 in Tables 1, 2, 5, 8, 9),
       migration strength alpha (value ?), KL-Top ratio (0.00 best, p.12), r = 2.0 (p.12)
D_base <- 128 sequences x 4096 tokens from WikiText2                      (p.5)
calibrate non-expert parts (QKV, gating network) on D_base                (p.5)
for each MoE layer (order, and FP vs quantized inputs: ?):
    # EA-CDB
    route the N = 128*4096 tokens of D_base; c_i <- tokens routed to expert i
    while some c_i < r*k*N/n:
        sample a new batch from the training set, route it, add it to D_expert, update c_i   (cap: ?)
    # EA-SA
    s^i_j    <- max|x^i_j|^alpha / max|W^i_j|^(1-alpha)          for each expert i   (Eq. 2)
    s^gate_j <- max|x_j|^alpha  / max|W^gate_j|^(1-alpha)
    sbar_j   <- max( A_i(s^i_j), s^gate_j )                       A = max | expert_frequency | router_logits (Eq. 6)
    RMSNorm gamma <- gamma / sbar;  W^i <- diag(sbar) W^i;  W^gate <- diag(sbar) W^gate       (Eqs. 7, 8)
    # EA-RCA
    theta = (Delta, z) of the router weights:
        minimise  E||x~ W~gate - x~ Q(W~gate)||^2 + E[ KL-Top(p_fp || p_quant) ]   (Eq. 10; solver: ?)
    # experts
    calibrate expert weight quantization parameters on D_base U D_expert         (p.5)
everything else (rotations, permutation, clipping, activation quantizers): the adapted DuQuant code (p.5), not described
```

Not stated: whether the per-expert maxima in EA-SA are computed on $\mathcal{D}_{base}$ or on $\mathcal{D}_{base}\cup\mathcal{D}_{expert}$; which operator $\mathbb{A}$ produced the Table 1 numbers; how DeepSeek-MoE's always-active shared experts (mentioned only in related work, p.11) enter the aggregation; whether DuQuant's rotation matrices are per expert or shared.

Fig. 3 (p.4) details not in the text: the aggregation is drawn as a block $f_\theta$ producing $\bar S$; the last expert box in panel 1 is labelled E 2 where E n is meant.

Cost figures given: only the $O(kd)$ per-token overhead that per-expert smoothing would have had (p.4) and the base calibration size, 128 x 4096 tokens (p.5). Not given: size of $\mathcal{D}_{expert}$, number of extra forward passes, quantization wall-clock, GPU type, memory, and any inference latency or throughput measurement.

## Experimental setup

- **Models (p.5, footnotes 1-3; p.13, footnote 4)**: DeepSeek-MoE-16B (`deepseek-ai/deepseek-moe-16b-base`), OLMoE-7B (`allenai/OLMoE-1B-7B-0924`), Mixtral-8x7B (`mistralai/Mixtral-8x7B-v0.1`); appendix only: Mixtral-8x22B (`mistralai/Mixtral-8x22B-v0.1`).
- **Bit widths**: W4A4, W3A4, W3A3, W2A4 (Table 1, p.6); weight-only 4-16, 3-16, 2-16 (Table 7, p.8); Mixtral-8x22B at 4-4, 3-3, 2-4 (Table 10, p.13). **The router is quantized at W8A8, not at the nominal width**, in Tables 1, 2, 5, 8 and 9 (captions). Tables 3, 7, 10 and 11 do not state the router precision. [Verification] Table 3's baseline rows are identical to the DuQuant W4A4 rows of Table 1 and to the w4a4, router w8a8 baseline of Table 4, so Table 3 was presumably run with a W8A8 router as well [Mine]. Tables 6 and 12 state no bit width at all.
- **Tensors quantized**: weights and activations (p.3). The KV cache is not mentioned. Which activations are quantized (attention products, softmax inputs) is not restated; the method runs inside an adaptation of the DuQuant repository (p.5).
- **Quantizer (p.5)**: asymmetric, per-channel for weights, per-token for activations, no group-wise quantization. Clipping ratios and whether DuQuant's learnable-clipping variant is used are not stated.
- **Calibration (p.5)**: 128 sequences of length 4096 from WikiText2 as $\mathcal{D}_{base}$, plus $\mathcal{D}_{expert}$ for expert weights with $r=2.0$ (p.12 calls this the default used throughout). The baseline paragraph says 128 text segments from WikiText2 without a length. Appendix B.4 swaps in C4 (Table 11, p.13) without giving sample count or length.
- **Evaluation (p.5)**: perplexity on WikiText2 and C4; zero-shot accuracy on ARC (reported as ARC-C and ARC-E), BoolQ, PIQA, WinoGrande. Sequence length 2048 for all evaluation tasks. The harness, the splits and the number of evaluation items are not stated.
- **Baselines and where their numbers come from**:
  - DuQuant, the only weight-and-activation baseline: re-run by the authors by adapting the official DuQuant repository to the three MoE models (p.5). How that baseline smooths the MoE-layer input (concatenated experts, per-expert, or not at all) is not stated.
  - Table 7 rows for GPTQ, MoEPTQ, MoQa, MoEQuant-AWQ, MoEQuant-GPTQ, MCMoE: the paper gives no source. MoEPTQ is never defined or cited in the text. See the trace below.
- **Hardware**: not stated. **Seeds / repeats**: none reported.

Trace of Table 7's baseline rows against PDFs in this project's inbox [Mine; `ptq/inbox/text/MoEQuant.txt`, `ptq/inbox/text/MC-MoE.txt`. [Verification] Every cell of this trace was re-checked against those two text files and holds. Notes for both papers were added to the project after this note was written (`MoEQuant.md`, `MC-MoE.md`)]:

| Rows in Table 7 | Identical numbers found in | Setting in that source | Other rows of the same source table |
|---|---|---|---|
| MoEQuant-AWQ, MoEQuant-GPTQ, 4-16 | MoEQuant Table 1 (its p.7) | MoEQuant calibrates on its own sampled data; symmetric per-channel weights (its p.7) | plain GPTQ, WikiText2-calibrated: DeepSeek-MoE-16B 6.66 / 9.39, Mixtral-8x7B 4.03 / 7.67; plain AWQ: 6.80 / 9.50 and 5.01 / 7.98 [Verification] |
| MoEQuant-AWQ, MoEQuant-GPTQ, 3-16 | MoEQuant Table 9 (its p.13) | same | plain GPTQ: DeepSeek-MoE-16B 7.17 / 11.66, Mixtral-8x7B 4.64 / 9.12; plain AWQ on DeepSeek-MoE-16B 4622 / 5505 and on Mixtral-8x7B 7.38 / 13.13 [Verification] |
| MCMoE 2.2-16, 2.05-16 | MC-MoE Table 7 (its p.16), mixed-precision rows | bit allocation calibrated on C4, 128 x 2048, then GPTQ; non-expert layers at 4 bits (its p.7) | uniform 2.00 bits: 16.38 |
| GPTQ, MoEPTQ, MoQa (OLMoE, DeepSeek) | not traceable locally | unknown | - |

FP references differ between papers on C4: MoEQuant prints 9.04 (DeepSeek-MoE-16B) and 6.87 (Mixtral-8x7B); EAQuant prints 9.10 and 6.98 (Table 1). WikiText2 FP values agree (6.51, 3.84).

## Results

### Table 1 (p.6): DuQuant vs EAQuant, router at W8A8

Accuracy in %, deltas in parentheses as printed (absolute points over DuQuant at the same width).

| Model | Method | W-A | Wiki2 PPL | C4 PPL | ARC-C | ARC-E | BoolQ | PIQA | WG | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMoE-7B | FP | 16-16 | 7.49 | 10.52 | 48.46 | 78.45 | 74.56 | 80.69 | 69.22 | 70.28 |
| OLMoE-7B | DuQuant | 4-4 | 8.64 | 11.51 | 46.25 | 74.83 | 71.28 | 77.53 | 63.54 | 66.69 |
| OLMoE-7B | EAQuant | 4-4 | 8.52 | 11.41 | 47.35 | 76.14 | 72.29 | 78.84 | 65.67 | 68.06 (+1.37) |
| OLMoE-7B | DuQuant | 3-4 | 10.77 | 13.59 | 41.64 | 70.71 | 65.75 | 75.35 | 63.06 | 63.30 |
| OLMoE-7B | EAQuant | 3-4 | 10.41 | 13.20 | 44.80 | 73.53 | 69.27 | 76.61 | 63.69 | 65.58 (+2.28) |
| OLMoE-7B | DuQuant | 3-3 | 16.88 | 19.23 | 34.64 | 61.20 | 57.22 | 67.79 | 56.12 | 55.39 |
| OLMoE-7B | EAQuant | 3-3 | 14.14 | 16.68 | 37.71 | 67.13 | 58.90 | 69.64 | 58.41 | 58.36 (+2.97) |
| OLMoE-7B | DuQuant | 2-4 | 8279.52 | 5508.23 | 24.15 | 34.01 | 41.19 | 55.28 | 51.46 | 41.22 |
| OLMoE-7B | EAQuant | 2-4 | 78.57 | 62.56 | 29.86 | 53.66 | 51.68 | 65.51 | 53.67 | 50.88 (+9.66) |
| DeepSeek-MoE-16B | FP | 16-16 | 6.51 | 9.10 | 47.70 | 75.88 | 72.81 | 80.41 | 70.40 | 69.44 |
| DeepSeek-MoE-16B | DuQuant | 4-4 | 7.10 | 9.85 | 43.52 | 72.43 | 70.80 | 76.93 | 65.67 | 65.87 |
| DeepSeek-MoE-16B | EAQuant | 4-4 | 7.06 | 9.78 | 44.03 | 72.90 | 71.35 | 78.89 | 67.96 | 67.02 (+1.15) |
| DeepSeek-MoE-16B | DuQuant | 3-4 | 8.28 | 11.41 | 40.44 | 70.20 | 65.23 | 76.22 | 61.64 | 62.75 |
| DeepSeek-MoE-16B | EAQuant | 3-4 | 8.19 | 11.14 | 42.49 | 71.17 | 65.17 | 75.35 | 66.22 | 64.08 (+1.33) |
| DeepSeek-MoE-16B | DuQuant | 3-3 | 14.02 | 18.63 | 31.66 | 57.95 | 62.54 | 66.81 | 57.06 | 55.20 |
| DeepSeek-MoE-16B | EAQuant | 3-3 | 11.62 | 15.31 | 35.15 | 60.82 | 61.68 | 71.44 | 57.62 | 57.34 (+2.14) |
| DeepSeek-MoE-16B | DuQuant | 2-4 | 10006.75 | 4114.85 | 23.98 | 29.38 | 39.79 | 53.43 | 50.43 | 39.40 |
| DeepSeek-MoE-16B | EAQuant | 2-4 | 138.27 | 82.51 | 25.94 | 45.12 | 55.99 | 64.58 | 54.62 | 49.25 (+9.85) |
| Mixtral-8x7B | FP | 16-16 | 3.84 | 6.98 | 55.80 | 83.29 | 84.56 | 83.41 | 75.85 | 76.58 |
| Mixtral-8x7B | DuQuant | 4-4 | 4.47 | 7.47 | 52.22 | 79.21 | 81.25 | 80.74 | 71.90 | 73.06 |
| Mixtral-8x7B | EAQuant | 4-4 | 4.44 | 7.42 | 52.13 | 81.73 | 82.23 | 81.07 | 73.88 | 74.21 (+1.15) |
| Mixtral-8x7B | DuQuant | 3-4 | 5.43 | 8.51 | 47.35 | 75.38 | 77.55 | 78.62 | 66.77 | 69.14 |
| Mixtral-8x7B | EAQuant | 3-4 | 5.27 | 8.23 | 50.68 | 78.45 | 78.69 | 79.05 | 69.30 | 71.23 (+2.09) |
| Mixtral-8x7B | DuQuant | 3-3 | 11.18 | 16.47 | 32.94 | 59.47 | 53.06 | 66.10 | 53.67 | 53.05 |
| Mixtral-8x7B | EAQuant | 3-3 | 7.46 | 10.98 | 40.87 | 67.21 | 67.58 | 74.76 | 61.88 | 62.46 (+9.41) |
| Mixtral-8x7B | DuQuant | 2-4 | 7626.38 | 6822.75 | 26.71 | 25.34 | 44.37 | 52.29 | 49.25 | 39.59 |
| Mixtral-8x7B | EAQuant | 2-4 | 21.94 | 25.24 | 32.00 | 57.15 | 55.90 | 67.46 | 54.46 | 53.40 (+13.81) |

What the table supports [Mine, arithmetic on Table 1]:

- The printed gains are absolute accuracy points, written with a percent sign in the prose (for example 53.40 - 39.59 = 13.81).
- W4A4: +1.37 / +1.15 / +1.15 points and WikiText2 PPL changes of -0.12 / -0.04 / -0.03 (C4: -0.10 / -0.07 / -0.05). EAQuant closes 38.2% / 32.2% / 32.7% of DuQuant's accuracy gap to FP; 2.2 to 2.4 points remain. [Verification] The paper's example of a reasoning-task gain, +2.52 on ARC-E for Mixtral-8x7B at W4A4 (pp.2, 5), is correct (81.73 vs 79.21). It is the largest of the 15 single-task changes at W4A4, and the same row holds the only W4A4 cell that goes down (ARC-C, -0.09).
- W3A4: +2.28 / +1.33 / +2.09 points; WikiText2 PPL -0.36 / -0.09 / -0.16.
- W3A3: +2.97 / +2.14 / +9.41 points; WikiText2 PPL 16.88 to 14.14, 14.02 to 11.62, 11.18 to 7.46. The large gain is on Mixtral, where DuQuant is 23.5 points below FP at this width and EAQuant 14.1.
- W2A4: +9.66 / +9.85 / +13.81 points, but EAQuant's own WikiText2 PPL is 78.57 / 138.27 / 21.94, i.e. 10.5x / 21.2x / 5.7x the FP value, and ARC-C (29.86, 25.94, 32.00), BoolQ (51.68, 55.99, 55.90) and WinoGrande (53.67, 54.62, 54.46) sit close to guessing (25% for four-option ARC, 50% for the binary tasks [FROM MEMORY]). Both methods are unusable here; the headline 13.81 comes from this regime.
- EAQuant is better on both perplexities and on the average in all 12 model-width pairs. Per task it is below DuQuant in 4 of 60 cells: DeepSeek 3-4 BoolQ (65.17 vs 65.23) and PIQA (75.35 vs 76.22), DeepSeek 3-3 BoolQ (61.68 vs 62.54), Mixtral 4-4 ARC-C (52.13 vs 52.22).

### Table 7 (p.8): weight-only comparison with MoE quantization methods

Perplexity only. Fractional widths are presumably average bits of mixed-precision methods [Mine: the paper does not explain them; for the MCMoE rows the trace above confirms it].

| Model | Method | W-A | WikiText2 | C4 |
|---|---|---|---|---|
| OLMoE-7B | GPTQ | 3-16 | 11.65 | 18.86 |
| OLMoE-7B | MoEPTQ | 3.26-16 | 15.44 | 26.04 |
| OLMoE-7B | MoQa | 2.95-16 | 10.59 | 18.42 |
| OLMoE-7B | EAQuant | 3-16 | 9.60 | 12.38 |
| DeepSeek-MoE-16B | MoEQuant-AWQ | 4-16 | 6.94 | 9.32 |
| DeepSeek-MoE-16B | MoEQuant-GPTQ | 4-16 | 6.78 | 9.22 |
| DeepSeek-MoE-16B | EAQuant | 4-16 | 6.70 | 9.18 |
| DeepSeek-MoE-16B | GPTQ | 3-16 | 10.47 | 15.19 |
| DeepSeek-MoE-16B | MoEPTQ | 3.31-16 | 8.49 | 15.61 |
| DeepSeek-MoE-16B | MoQa | 2.98-16 | 7.94 | 13.49 |
| DeepSeek-MoE-16B | MoEQuant-AWQ | 3-16 | 5100 | 4924 |
| DeepSeek-MoE-16B | MoEQuant-GPTQ | 3-16 | 7.55 | 10.88 |
| DeepSeek-MoE-16B | EAQuant | 3-16 | 7.27 | 10.04 |
| Mixtral-8x7B | MoEQuant-AWQ | 4-16 | 5.15 | 7.84 |
| Mixtral-8x7B | MoEQuant-GPTQ | 4-16 | 4.12 | 7.34 |
| Mixtral-8x7B | EAQuant | 4-16 | 4.03 | 7.10 |
| Mixtral-8x7B | MoEQuant-AWQ | 3-16 | 8.77 | 11.44 |
| Mixtral-8x7B | MoEQuant-GPTQ | 3-16 | 4.90 | 8.24 |
| Mixtral-8x7B | EAQuant | 3-16 | 4.49 | 7.47 |
| Mixtral-8x7B | MCMoE | 2.2-16 | 5.72 | - |
| Mixtral-8x7B | MCMoE | 2.05-16 | 5.91 | - |
| Mixtral-8x7B | EAQuant | 2-16 | 5.65 | 8.56 |

Within the table EAQuant has the lowest printed perplexity in every block (p.8). Against FP (Table 1) [Mine]: OLMoE 3-16 is +2.11 / +1.86 (WikiText2 / C4); DeepSeek 4-16 +0.19 / +0.08, 3-16 +0.76 / +0.94; Mixtral 4-16 +0.19 / +0.12, 3-16 +0.65 / +0.49, 2-16 +1.81 / +1.58. Which EAQuant components are active in a weight-only run, and the router precision, are not stated.

### Table 10 (p.13): Mixtral-8x22B, perplexity only

| Method | W-A | WikiText2 | C4 |
|---|---|---|---|
| FP | 16-16 | 2.83 | 6.34 |
| DuQuant | 4-4 | 3.40 | 6.72 |
| EAQuant | 4-4 | 3.31 (-0.09) | 6.65 (-0.07) |
| DuQuant | 3-3 | 6.20 | 9.95 |
| EAQuant | 3-3 | 5.39 (-0.81) | 8.70 (-1.25) |
| DuQuant | 2-4 | 108.66 | 100.61 |
| EAQuant | 2-4 | 7.07 (-101.59) | 10.72 (-89.89) |

No W3A4 row and no accuracy for this model. [Verification] The router precision is not stated for this table. Relative to FP [Mine]: EAQuant is at 1.17x / 1.05x (WikiText2 / C4) at W4A4, 1.90x / 1.37x at W3A3 and 2.50x / 1.69x at W2A4. DuQuant's W2A4 perplexity here (108.66, 38x FP) is far below its W2A4 values on the three smaller models (7,626 to 10,007 in Table 1) but still unusable; EAQuant's 7.07 is degraded rather than collapsed.

### Table 11 (p.13): OLMoE-7B calibrated on C4 instead of WikiText2

| Method | W-A | Calib. | Wiki2 PPL | C4 PPL | ARC-C | ARC-E | BoolQ | PIQA | WinoGrande | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|
| FP | 16-16 | - | 7.49 | 10.52 | 48.46 | 78.45 | 74.56 | 80.69 | 69.22 | 70.28 |
| DuQuant | 4-4 | C4 | 8.65 | 11.48 | 46.75 | 75.00 | 70.89 | 77.64 | 63.69 | 66.79 |
| EAQuant | 4-4 | C4 | 8.57 | 11.43 | 47.61 | 75.92 | 72.51 | 77.86 | 66.93 | 68.17 (+1.38) |
| DuQuant | 3-4 | C4 | 10.91 | 13.53 | 43.69 | 72.98 | 69.11 | 75.30 | 61.01 | 64.42 |
| EAQuant | 3-4 | C4 | 10.52 | 13.16 | 44.71 | 73.99 | 67.86 | 76.71 | 64.01 | 65.46 (+1.04) |

Against the WikiText2-calibrated rows of Table 1 [Mine]: at W4A4 neither method moves (DuQuant 66.69 to 66.79, EAQuant 68.06 to 68.17). At W3A4 the DuQuant baseline moves by +1.12 points (63.30 to 64.42) while EAQuant moves by -0.12 (65.58 to 65.46), so the margin halves from +2.28 to +1.04, and EAQuant's BoolQ (67.86) falls below DuQuant's (69.11). In-domain calibration is worth about 0.1 PPL at W3A4 (WikiText2 PPL 10.41 vs 10.52 for EAQuant, 10.77 vs 10.91 for DuQuant).

## Ablations and sensitivity

All ablations are add-one or add-two on top of DuQuant. There is no leave-one-out from the full method, no ablation on Mixtral-8x7B except Table 3, and none at W3A3 or W2A4, where the largest gains are.

### Table 2 (p.6): components at W3A4, router W8A8

| EA-SA | EA-RCA | EA-CDB | OLMoE ARC-C | ARC-E | BoolQ | PIQA | WG | Avg. | DeepSeek ARC-C | ARC-E | BoolQ | PIQA | WG | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| - | - | - | 41.64 | 70.71 | 65.75 | 75.35 | 63.06 | 63.30 | 40.44 | 70.20 | 65.23 | 76.22 | 61.64 | 62.75 |
| yes | - | - | 43.43 | 74.20 | 68.62 | 76.93 | 63.93 | 65.42 (+2.12) | 40.70 | 69.70 | 68.38 | 76.82 | 62.75 | 63.67 (+0.92) |
| - | yes | - | 41.64 | 71.76 | 69.08 | 75.52 | 62.98 | 64.20 (+1.90) | 41.89 | 69.82 | 63.55 | 76.01 | 64.48 | 63.15 (+0.40) |
| - | - | yes | 40.27 | 70.16 | 67.71 | 75.84 | 64.25 | 63.65 (+0.35) | 40.10 | 69.53 | 64.59 | 76.06 | 64.01 | 62.86 (+0.11) |
| yes | yes | - | 44.69 | 73.57 | 68.93 | 76.71 | 63.54 | 65.49 (+2.19) | 41.61 | 70.81 | 64.93 | 76.28 | 65.43 | 63.81 (+1.06) |
| yes | yes | yes | 44.80 | 73.53 | 69.27 | 76.61 | 63.69 | 65.58 (+2.28) | 42.49 | 71.17 | 65.17 | 75.35 | 66.22 | 64.08 (+1.33) |

[Mine] The +1.90 in the EA-RCA-only OLMoE row is a misprint: 64.20 - 63.30 = 0.90, and Table 4 prints +0.90 for the identical row. Marginal contributions: EA-RCA on top of EA-SA adds +0.07 (OLMoE) and +0.14 (DeepSeek); EA-CDB on top of both adds +0.09 and +0.27. EA-SA alone delivers 2.12 of the 2.28 points on OLMoE and 0.92 of 1.33 on DeepSeek. Missing rows: EA-SA + EA-CDB and EA-RCA + EA-CDB.

### Table 3 (p.7): aggregation operator in EA-SA, W4A4

| Model | Method | Wiki2 PPL | C4 PPL | ARC-C | ARC-E | BoolQ | PIQA | WinoGrande | Avg. |
|---|---|---|---|---|---|---|---|---|---|
| OLMoE-7B | FP | 7.49 | 10.52 | 48.46 | 78.45 | 74.56 | 80.69 | 69.22 | 70.28 |
| OLMoE-7B | Baseline (DuQuant) | 8.64 | 11.51 | 46.25 | 74.83 | 71.28 | 77.53 | 63.54 | 66.69 |
| OLMoE-7B | + maximum | 8.54 | 11.43 | 47.44 | 75.04 | 72.45 | 79.27 | 65.27 | 67.89 (+1.20) |
| OLMoE-7B | + expert_frequency | 8.56 | 11.46 | 45.14 | 76.09 | 71.38 | 78.94 | 66.06 | 67.52 (+0.83) |
| OLMoE-7B | + router_logits | 8.57 | 11.47 | 45.99 | 75.63 | 71.44 | 78.45 | 65.51 | 67.40 (+0.71) |
| DeepSeek-MoE-16B | FP | 6.51 | 9.10 | 47.70 | 75.88 | 72.81 | 80.41 | 70.40 | 69.44 |
| DeepSeek-MoE-16B | Baseline (DuQuant) | 7.10 | 9.85 | 43.52 | 72.43 | 70.80 | 76.93 | 65.67 | 65.87 |
| DeepSeek-MoE-16B | + maximum | 7.09 | 9.83 | 44.03 | 73.44 | 69.57 | 78.51 | 65.90 | 66.29 (+0.42) |
| DeepSeek-MoE-16B | + expert_frequency | 7.08 | 9.81 | 43.17 | 73.19 | 69.39 | 78.07 | 68.51 | 66.47 (+0.60) |
| DeepSeek-MoE-16B | + router_logits | 7.07 | 9.80 | 44.58 | 73.52 | 69.23 | 78.24 | 69.02 | 66.92 (+1.05) |
| Mixtral-8x7B | FP | 3.84 | 6.98 | 55.80 | 83.29 | 84.56 | 83.41 | 75.85 | 76.58 |
| Mixtral-8x7B | Baseline (DuQuant) | 4.47 | 7.47 | 52.22 | 79.21 | 81.25 | 80.74 | 71.90 | 73.06 |
| Mixtral-8x7B | + maximum | 4.47 | 7.46 | 53.06 | 80.02 | 82.21 | 81.51 | 70.81 | 73.52 (+0.46) |
| Mixtral-8x7B | + expert_frequency | 4.44 | 7.43 | 53.29 | 80.43 | 82.63 | 81.07 | 72.49 | 73.98 (+0.92) |
| Mixtral-8x7B | + router_logits | 4.45 | 7.45 | 53.58 | 79.67 | 82.42 | 81.18 | 71.58 | 73.69 (+0.63) |

[Mine] Maximum is best on OLMoE only. router_logits is best on DeepSeek (+1.05 vs +0.42) and expert_frequency on Mixtral (+0.92 vs +0.46). Averaged over the three models the printed gains are 0.69 (maximum), 0.78 (expert_frequency), 0.80 (router_logits), so the maximum is the weakest on average. The text's statement that maximum gives the strongest overall improvement (p.7) rests on the OLMoE row. On DeepSeek and Mixtral the best single operator alone (66.92, 73.98) is within 0.10 and 0.23 points of the full three-component EAQuant in Table 1 (67.02, 74.21).

### Table 4 (p.7): EA-RCA alone on OLMoE-7B at different router widths

| Setting | Method | Wiki2 PPL | C4 PPL | ARC-C | ARC-E | BoolQ | PIQA | WG | Avg. |
|---|---|---|---|---|---|---|---|---|---|
| - | FP | 7.49 | 10.52 | 48.46 | 78.45 | 74.56 | 80.69 | 69.22 | 70.28 |
| w3a4, router w3a4 | Baseline | 11.09 | 13.95 | 40.70 | 71.84 | 62.69 | 75.24 | 61.17 | 62.33 |
| w3a4, router w3a4 | + EA-RCA | 11.07 | 13.94 | 40.87 | 71.51 | 67.55 | 75.73 | 62.51 | 63.63 (+1.30) |
| w3a4, router w4a4 | Baseline | 10.94 | 13.68 | 40.70 | 71.25 | 64.98 | 75.63 | 62.43 | 63.00 |
| w3a4, router w4a4 | + EA-RCA | 10.85 | 13.67 | 40.96 | 71.55 | 68.04 | 75.30 | 64.09 | 63.99 (+0.99) |
| w3a4, router w8a8 | Baseline | 10.77 | 13.59 | 41.64 | 70.71 | 65.75 | 75.35 | 63.06 | 63.30 |
| w3a4, router w8a8 | + EA-RCA | 10.71 | 13.56 | 41.64 | 71.76 | 69.08 | 75.52 | 62.98 | 64.20 (+0.90) |
| w4a4, router w8a8 | Baseline | 8.64 | 11.51 | 46.25 | 74.83 | 71.28 | 77.53 | 63.54 | 66.69 |
| w4a4, router w8a8 | + EA-RCA | 8.60 | 11.48 | 46.76 | 75.97 | 72.14 | 77.80 | 67.17 | 67.97 (+1.28) |

[Mine]
- Cost of a low-bit router in the baseline rows: going from a W8A8 to a W3A4 router costs 0.97 accuracy points (63.30 to 62.33) and 0.32 WikiText2 PPL (10.77 to 11.09). There is no FP-router row, so the cost of the W8A8 router itself is not measured.
- EA-RCA moves WikiText2 perplexity by 0.02 to 0.09 (C4 by 0.01 to 0.03) and the average accuracy by 0.90 to 1.30. The accuracy gain is concentrated in one task per setting: BoolQ at W3A4 (+4.86, +3.06, +3.33, which is 74%, 62% and 74% of the summed five-task gain) and WinoGrande at W4A4 (+3.63, 57%). [Verification: the earlier wording put the whole gain in one task.] A second task adds 1.05 to 1.66 points in each setting (WinoGrande +1.34 and +1.66 at router w3a4 and w4a4; ARC-E +1.05 and +1.14 in the two router w8a8 settings). Some cells go the other way (ARC-E -0.33 at router w3a4, PIQA -0.33 at router w4a4, WG -0.08 at router w8a8).
- With a 3-bit router plus EA-RCA the average (63.63) is above the baseline with an 8-bit router (63.30), while perplexity stays worse (11.07 vs 10.77). A method that only restores routing fidelity should not beat a nearly lossless router, so part of the accuracy movement is something other than routing fidelity, or noise.

### Table 8 (p.12): KL-Top ratio, OLMoE-7B, W4A4, router W8A8, EA-RCA alone

| KL-Top α | Wiki2 PPL | C4 PPL | ARC-C | ARC-E | BoolQ | PIQA | WG | Avg. |
|---|---|---|---|---|---|---|---|---|
| Baseline | 8.64 | 11.51 | 46.25 | 74.83 | 71.28 | 77.53 | 63.54 | 66.69 |
| 0.00 | 8.60 | 11.48 | 46.76 | 75.97 | 72.14 | 77.80 | 67.17 | 67.97 (+1.28) |
| 0.25 | 8.61 | 11.50 | 45.39 | 75.38 | 71.65 | 78.73 | 66.22 | 67.47 (+0.78) |
| 0.50 | 8.63 | 11.51 | 46.33 | 75.08 | 70.86 | 78.56 | 65.90 | 67.35 (+0.66) |
| 0.75 | 8.61 | 11.49 | 46.08 | 76.01 | 71.07 | 78.40 | 66.38 | 67.59 (+0.90) |
| 1.00 | 8.64 | 11.51 | 46.50 | 75.42 | 71.35 | 78.13 | 64.56 | 67.19 (+0.50) |

[Mine] The $\alpha=0.00$ row is identical to the EA-RCA row of Table 4 at w4a4, so the main experiments use $\alpha=0$. The trend is not monotone (0.78, 0.66, 0.90, 0.50), the spread between settings is driven by WinoGrande (64.56 to 67.17), and perplexity barely moves (8.60 to 8.64). There is no row with the MSE term alone or the KL term alone.

### Tables 5 (p.7) and 9 (p.13): magnification ratio r, OLMoE-7B, W4A4, router W8A8, EA-CDB alone

Table 5 prints only the Avg. column of Table 9.

| r | ARC-C | ARC-E | BoolQ | PIQA | WG | Avg. |
|---|---|---|---|---|---|---|
| 0.0 | 46.25 | 74.83 | 71.28 | 77.53 | 63.54 | 66.69 |
| 1.0 | 44.97 | 75.42 | 72.11 | 77.97 | 65.04 | 67.10 |
| 2.0 | 46.50 | 76.01 | 72.26 | 78.24 | 65.90 | 67.78 |
| 4.0 | 45.95 | 75.97 | 71.97 | 78.18 | 65.29 | 67.47 |
| 8.0 | 46.08 | 76.01 | 71.99 | 77.42 | 65.11 | 67.32 |

[Mine] r = 0 reproduces the DuQuant row exactly, so this is DuQuant plus EA-CDB only. Gains over r = 0: +0.41, +1.09, +0.78, +0.63. No perplexity is given for this sweep. The size of $\mathcal{D}_{expert}$ at each r is not reported.

### Table 6 (p.8): quantization error of the down-projection weights of the 64 experts in OLMoE layer 15

| Metric | w/o EA-CDB | w/ EA-CDB | Reduction |
|---|---|---|---|
| Mean | 0.0144 | 0.0116 | 19.4% |
| Median | 0.0116 | 0.0098 | 15.5% |
| Max | 0.0381 | 0.0361 | 5.2% |
| Min | 0.0069 | 0.0032 | 53.6% |
| Std | 0.0070 | 0.0064 | 8.6% |
| # RE (experts with reduced error) | - | 56 / 64 | 87.5% |

The error metric is not defined (norm, relative or absolute, weight or output error), nor the bit width of this measurement.

### Table 12 (p.14): per-expert quantization error (QE), OLMoE layer 15

ΔQE = QE with EA-CDB minus QE without. The Reduction column is printed without a unit (percent by the arithmetic).

| ID | QE w/o | QE w/ | ΔQE | Reduction | ID | QE w/o | QE w/ | ΔQE | Reduction |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0195 | 0.0174 | -0.0021 | 10.8 | 32 | 0.0132 | 0.0060 | -0.0072 | 54.5 |
| 1 | 0.0381 | 0.0303 | -0.0078 | 20.5 | 33 | 0.0092 | 0.0032 | -0.0060 | 65.2 |
| 2 | 0.0283 | 0.0151 | -0.0132 | 46.6 | 34 | 0.0125 | 0.0077 | -0.0048 | 38.4 |
| 3 | 0.0128 | 0.0101 | -0.0027 | 21.1 | 35 | 0.0107 | 0.0085 | -0.0022 | 20.6 |
| 4 | 0.0179 | 0.0168 | -0.0011 | 6.1 | 36 | 0.0257 | 0.0184 | -0.0073 | 28.4 |
| 5 | 0.0104 | 0.0090 | -0.0014 | 13.5 | 37 | 0.0106 | 0.0064 | -0.0042 | 39.6 |
| 6 | 0.0078 | 0.0070 | -0.0008 | 10.3 | 38 | 0.0110 | 0.0098 | -0.0012 | 10.9 |
| 7 | 0.0372 | 0.0361 | -0.0011 | 3.0 | 39 | 0.0105 | 0.0086 | -0.0019 | 18.1 |
| 8 | 0.0075 | 0.0059 | -0.0016 | 21.3 | 40 | 0.0134 | 0.0106 | -0.0028 | 20.9 |
| 9 | 0.0086 | 0.0058 | -0.0028 | 32.6 | 41 | 0.0173 | 0.0162 | -0.0011 | 6.4 |
| 10 | 0.0179 | 0.0155 | -0.0024 | 13.4 | 42 | 0.0101 | 0.0086 | -0.0015 | 14.9 |
| 11 | 0.0104 | 0.0076 | -0.0028 | 26.9 | 43 | 0.0109 | 0.0093 | -0.0016 | 14.7 |
| 12 | 0.0151 | 0.0123 | -0.0028 | 18.5 | 44 | 0.0091 | 0.0056 | -0.0035 | 38.5 |
| 13 | 0.0270 | 0.0187 | -0.0083 | 30.7 | 45 | 0.0111 | 0.0102 | -0.0009 | 8.1 |
| 14 | 0.0116 | 0.0108 | -0.0008 | 6.9 | 46 | 0.0101 | 0.0094 | -0.0007 | 6.9 |
| 15 | 0.0147 | 0.0142 | -0.0005 | 3.4 | 47 | 0.0209 | 0.0175 | -0.0034 | 16.3 |
| 16 | 0.0096 | 0.0073 | -0.0023 | 24.0 | 48 | 0.0083 | 0.0071 | -0.0012 | 14.5 |
| 17 | 0.0161 | 0.0108 | -0.0053 | 32.9 | 49 | 0.0145 | 0.0139 | -0.0006 | 4.1 |
| 18 | 0.0160 | 0.0101 | -0.0059 | 36.9 | 50 | 0.0095 | 0.0074 | -0.0021 | 22.1 |
| 19 | 0.0134 | 0.0057 | -0.0077 | 57.5 | 51 | 0.0095 | 0.0080 | -0.0015 | 15.8 |
| 20 | 0.0089 | 0.0080 | -0.0009 | 10.1 | 52 | 0.0258 | 0.0232 | -0.0026 | 10.1 |
| 21 | 0.0152 | 0.0134 | -0.0018 | 11.8 | 53 | 0.0076 | 0.0066 | -0.0010 | 13.2 |
| 22 | 0.0074 | 0.0068 | -0.0006 | 8.1 | 54 | 0.0164 | 0.0128 | -0.0036 | 22.0 |
| 23 | 0.0108 | 0.0102 | -0.0006 | 5.6 | 55 | 0.0102 | 0.0103 | +0.0001 | -1.0 |
| 24 | 0.0111 | 0.0083 | -0.0028 | 25.2 | 56 | 0.0205 | 0.0166 | -0.0039 | 19.0 |
| 25 | 0.0129 | 0.0121 | -0.0008 | 6.2 | 57 | 0.0069 | 0.0064 | -0.0005 | 7.2 |
| 26 | 0.0142 | 0.0138 | -0.0004 | 2.8 | 58 | 0.0204 | 0.0200 | -0.0004 | 2.0 |
| 27 | 0.0095 | 0.0080 | -0.0015 | 15.8 | 59 | 0.0120 | 0.0113 | -0.0007 | 5.8 |
| 28 | 0.0223 | 0.0205 | -0.0018 | 8.1 | 60 | 0.0262 | 0.0220 | -0.0042 | 16.0 |
| 29 | 0.0202 | 0.0205 | +0.0003 | -1.5 | 61 | 0.0075 | 0.0073 | -0.0002 | 2.7 |
| 30 | 0.0098 | 0.0094 | -0.0004 | 4.1 | 62 | 0.0109 | 0.0113 | +0.0004 | -3.7 |
| 31 | 0.0116 | 0.0108 | -0.0008 | 6.9 | 63 | 0.0098 | 0.0083 | -0.0015 | 15.3 |

The text singles out experts 19, 32 and 33 as rarely activated experts with the largest reductions (p.13). Activation counts for layer 15 are not given, so the link between rarity and reduction cannot be checked from the PDF. [Mine: before EA-CDB these three ranked 25th, 27th and 54th of 64 by error, so they were not the worst-quantized experts.] [Verification] They do have the three largest percentage reductions (65.2, 57.5, 54.5). By absolute change the largest drops are experts 2, 13 and 1 (-0.0132, -0.0083, -0.0078), and over the 64 experts the percentage reduction is uncorrelated with the error before EA-CDB (correlation 0.01, my arithmetic).

### Cross-table reading of the components at W4A4 on OLMoE-7B [Mine]

Each component alone on top of DuQuant gives +1.20 (EA-SA with maximum, Table 3), +1.28 (EA-RCA, Tables 4 and 8) and +1.09 (EA-CDB at r = 2, Table 9: 67.78 - 66.69). All three together give +1.37 (Table 1). The individual gains sum to 3.57, so they overlap almost completely: any single component recovers 80% to 93% of the full gain. At W3A4 (Table 2) the sums are 3.37 vs 2.28 (OLMoE) and 1.43 vs 1.33 (DeepSeek). The claim that the three components are complementary (p.7) is supported only weakly, by the DeepSeek W3A4 column.

## Limitations

### Stated by the authors (p.8)

Performance degrades in ultra-low-bit regimes, with W1A4 as the example, which the authors attribute to a granularity-sparsity trade-off and say requires QAT to recover; QAT's compute cost and data dependence limit its use; hybrid PTQ-QAT and expert-specific calibration are suggested as future work. No W1A4 numbers are shown.

### Mine

1. **One weight-and-activation baseline, re-run by the authors.** DuQuant is the only W+A baseline and is used at W3A4, W3A3 and W2A4, widths the DuQuant paper itself never reports (per `ptq/papers/DuQuant.md`, it evaluates only W4A4 and W6A6). Which DuQuant variant was run (plain or with learned clipping), its migration strength and its clipping ratios are not stated. SmoothQuant, OmniQuant, FlatQuant and OSTQuant are cited (pp.3, 11) but not compared.
2. **Calibration budget is not matched.** EA-CDB adds $\mathcal{D}_{expert}$; at r = 2 that is at least a doubling of expert calibration tokens by construction (see Mathematics). The base sequences are 4096 tokens long (p.5), DuQuant's own default is 2048 (DuQuant note), and the length used for the baseline is not stated. The paper objects to MoEQuant's self-generated calibration data on fairness grounds (pp.1, 3) while changing the calibration set itself. [Verification: EA-CDB draws additional real text from the same corpus instead of generating text, which is the distinction the paper relies on; the number of calibration tokens and their selection by routing statistics still differ from the baseline's.] There is no control that gives DuQuant the same number of extra, unbalanced tokens.
3. **No seeds, no variance.** Every number is a single run. [FROM MEMORY for evaluation-set sizes: ARC-C 1,172, ARC-E 2,376, BoolQ 3,270, PIQA 1,838, WinoGrande 1,267 items.] With those sizes the binomial standard error of a five-task mean is about 0.5 points and about 0.7 for the difference of two independent means; pairing on the same items would shrink it by an unknown amount. The W4A4 headline gains (1.15 to 1.37) are 1.6 to 1.9 of those unpaired difference standard errors. Differences between ablation variants are about one such standard error or less: 0.07 to 0.27 points for the marginal rows of Table 2, and best-to-worst spreads of up to 0.63 in Table 3 (DeepSeek-MoE), 0.68 in Table 9 (r from 1 to 8) and 0.78 in Table 8 [Verification: the earlier wording gave 0.1 to 0.5 points for all four tables]. The baseline alone moves 1.12 points at W3A4 when the calibration corpus changes (Table 11).
4. **Hyperparameters are selected on the reporting tasks.** r = 2.0 (Table 9), KL-Top ratio 0 (Table 8) and the aggregation operator (Table 3) are chosen by the same five-task average that the paper reports, on OLMoE-7B, with no held-out split.
5. **Router sensitivity is asserted more strongly than shown.** The router is kept at W8A8 in the main comparison (Table 1) and, where the caption states it, in every ablation except Table 4. The only test of lower router precision is the baseline rows of Table 4 on one model at W3A4 (0.97 points, 0.32 PPL between W8A8 and W3A4). Figs. 2(b) and 6 plot per-expert routed-token-count differences for quantized routers without EA-RCA, with no printed values and no curve after EA-RCA; no token-level agreement metric (top-$k$ overlap, flip rate) is reported with or without EA-RCA [Verification: the earlier wording said no routing metric at all was reported]. The claim that EA-RCA preserves expert selection therefore rests on downstream accuracy only. In Fig. 6 the W8A8 curves for OLMoE and DeepSeek-MoE are visually near zero, yet EA-RCA is credited with +0.90 and +1.28 points at that router precision on OLMoE. [Verification] On Mixtral-8x7B the W8A8 curve of Fig. 6 is of the same size as the W4A4 and W3A3 curves (see Evidence), so the W8A8 router used throughout is not shown to be routing-neutral for the model with the largest reported gains, and there is no EA-RCA ablation on that model.
6. **Component evidence is thin.** See the cross-table reading above: near-total overlap at W4A4, marginal contributions of EA-RCA and EA-CDB of 0.07 to 0.27 points at W3A4, no ablation where the big gains are (W3A3, W2A4, Mixtral), no leave-one-out.
7. **The aggregation claim does not match Table 3**, and the operator used for Table 1 is not stated (see Table 3 notes). Eqs. 3 and 5 hold as strict inequalities only for the maximum and describe the activation side only.
8. **The W2A4 regime is collapsed for both methods on the three main models.** The text describes EAQuant's perplexity there as stable (pp.2, 6); Table 1 shows 21.94 to 138.27 against FP 3.84 to 7.49 and accuracies near guessing on three of five tasks. The abstract's upper figure, 13.81, is from this regime. [Verification] The exception is the appendix-only Mixtral-8x22B (Table 10), where EAQuant at W2A4 reaches 7.07 / 10.72 against FP 2.83 / 6.34. That table has perplexity only, so whether accuracy survives there is not shown.
9. **Comparison with MoE methods (Table 7) is not like-for-like.** It is perplexity-only and weight-only. Sources are not given. By the trace above: (a) the MoEQuant rows were calibrated on MoEQuant's own sampled data while EAQuant calibrates on WikiText2 and is scored on WikiText2; the MoEQuant paper itself attributes low WikiText2 perplexity of WikiText2-calibrated methods to overfitting (its Table 1 caption and p.8); (b) under WikiText2 calibration the plain GPTQ rows printed in the MoEQuant paper are at or below EAQuant on WikiText2 in three of four cells (DeepSeek 4-bit 6.66 vs 6.70, Mixtral 4-bit 4.03 vs 4.03, DeepSeek 3-bit 7.17 vs 7.27; Mixtral 3-bit 4.64 vs 4.49 favours EAQuant), and Table 7 instead lists a much weaker GPTQ for DeepSeek 3-bit (10.47 / 15.19) of unknown origin [Verification: on C4 the same four comparisons all favour EAQuant (9.18 vs 9.39, 7.10 vs 7.67, 10.04 vs 11.66, 7.47 vs 9.12) even though EAQuant's FP C4 reference is the higher one; the fair summary is a tie or loss in three of four cells of the in-domain WikiText2 column and a win in all four C4 cells, subject to (c)]; (c) FP C4 values differ between the papers, so C4 columns are not on one protocol; (d) the MCMoE rows are average bit widths over experts with other layers at 4 bits and C4 calibration; (e) MoEPTQ is undefined. The conclusion's statement that EAQuant beats prior MoE quantization methods by up to 13.81% (p.8) mixes Table 1 (DuQuant, a dense-model method) with Table 7.
10. **Evaluation is perplexity plus five multiple-choice tasks.** No generation, code, math or long-context evaluation. Calibration and one of the two perplexity benchmarks share a corpus (WikiText2); the C4-calibration check exists only for OLMoE-7B at W4A4 and W3A4. No evidence of test-item leakage, but the split used for evaluation is never named.
11. **Overhead is unreported.** No quantization time, no count of extra forward passes for EA-CDB, no memory, no hardware. The statement that the method adds no computational overhead (p.2) is argued for the merged smoothing vector only; no latency is measured, and DuQuant's rotations are applied online (DuQuant note: 8.9% to 9.3% extra compute for one permutation on dense models). How those rotations are organised across experts is not described.
12. **EA-CDB is under-specified.** No stopping cap for near-dead experts, no report of how much data was added, error metric of Tables 6 and 12 undefined, one layer of one model. The main-text statement that robustness improves for all experts, not just a subset (p.8), is contradicted by the three experts with increased error in Table 12; the appendix text itself concedes that a small number of experts get slightly worse (p.13) [Verification: softened, the overstatement is confined to the p.8 sentence]. The power-law description of expert usage (p.3) is not backed by a fit.
13. **Missing method details**: migration strength, solver for Eq. 10, loss weighting, handling of DeepSeek-MoE's shared experts, the second input-side matrix of gated expert FFNs, and the scope of activation quantization.
14. **Premise check.** DuQuant's W4A4 loss on these MoE models (3.52 to 3.59 points, Table 1) is close to what the DuQuant note records for dense LLaMA2-7B on its own six tasks (60.57 vs 63.72). At W4A4 the tables do not show that MoE models are much harder for an existing method than dense ones; the separation appears at W3A3 and below.
15. **Prior W4A4 results on Mixtral are not cited.** Atom reports 4.41 WikiText2 PPL for Mixtral-8x7B at W4A4 (Atom-verified note, Atom Table 4), against 4.44 for EAQuant and 4.47 for DuQuant here. Atom keeps 128 outlier channels at 8 bits and uses groups of 128, so the bit budget differs, but the number shows that the present W4A4 Mixtral result is not ahead of earlier work.
16. **Two smaller over-statements.** The text says EAQuant outperforms DuQuant in all evaluated settings (p.5); that holds for averages and perplexities, not for 4 of the 60 task cells of Table 1 nor for BoolQ at W3A4 in Table 11. The appendix concludes that EAQuant is not sensitive to the calibration corpus (p.13); that rests on one model at two widths, and at W3A4 the margin over DuQuant halves because the baseline improves with C4.

Claims that the tables do not support are collected in items 5, 7, 8, 9, 12 and 16.

### Internal inconsistencies (as printed)

- Table 2 (p.6), OLMoE, EA-RCA only: printed (+1.90); 64.20 - 63.30 = 0.90, and Table 4 (p.7) prints (+0.90) for the same numbers.
- Table 6 (p.8) vs Table 12 (p.14). Recomputing from the 64 printed rows of Table 12 [Mine]: mean 0.0143 without and 0.0118 with EA-CDB (17.4% lower), median 0.0116 and 0.01015 (12.5% lower), standard deviation 0.0068 and 0.0060 (11.4% lower), maximum and minimum as printed. Table 6 prints 0.0144 / 0.0116 (19.4%), 0.0116 / 0.0098 (15.5%), 0.0070 / 0.0064 (8.6%). The with-EA-CDB mean and median and both standard deviations differ by more than rounding of four-decimal entries allows.
- Table 6 prints 56 / 64 experts with reduced error (87.5%); Table 12 shows 61 negative and 3 positive ΔQE (experts 29, 55, 62), i.e. 61 / 64. [Mine: 56 would result from counting only reductions above about 3.4%.]
- p.4: the scaled expert weight is written as $\mathbf{W}^{i}\mathrm{diag}(s^{i})$ and as $\mathrm{diag}(s^{i})\mathbf{W}^{i}$ in the same sentence.
- Calibration sequence length is 4096 in Sec. 2.4 (p.5), while the setup paragraph speaks of 128 segments without a length and of sequence length 2048 for evaluation (p.5).
- p.7 states that removing EA-RCA degrades performance; the rows of Table 4 are DuQuant with and without EA-RCA, not the full method with and without it.
- p.7 calls the aggregation task-aware; nothing in Sec. 2.2 uses task information.
- Sec. 3.3 (p.8) ends in mid-sentence, without a full stop.
- Fig. 3 (p.4) labels the last expert E 2. The arXiv stamp is dated 1 Feb 2026 and the footer February 3, 2026 (p.1).
- [Verification] p.15 says Fig. 2(a) illustrates the pattern with a subset of experts. Its OLMoE and Mixtral bars sum to all 64 and all 8 experts; what Fig. 2(a) selects is layers (and, for DeepSeek-MoE, the leading channels). The same paragraph says the patterns hold consistently across the MoE layers; in the All Tokens column of Fig. 5 a single top-1 channel is shared by more than half of the experts in 3 of 16 OLMoE layers, 5 of 27 DeepSeek-MoE layers and 24 of 32 Mixtral layers (see Evidence).
- [Verification] p.3 says lower bit-widths amplify the token-distribution disparities (Fig. 2(b)). In the Mixtral-8x7B panel of Fig. 6 the W4A4 curve lies above the W3A3 curve at experts 4 and 5 and the W8A8 curve is of the same size (visual reading).

## Relation to other work in this project

- **DuQuant** (`DuQuant.md`): EAQuant is DuQuant plus three MoE-specific changes, and DuQuant is its only W+A baseline. New relative to that note: DuQuant numbers at W3A4, W3A3 and W2A4 (as run by the EAQuant authors on MoE models), where DuQuant collapses at 2-bit weights (Table 1). On calibration, the DuQuant note records near-zero sensitivity to the calibration corpus at W4A4 on LLaMA2-7B; Table 11 here agrees at W4A4 (66.69 vs 66.79 on OLMoE) and partly contradicts it at W3A4, where the DuQuant average moves by 1.12 points between WikiText2 and C4. That is one data point for the question that note left open, whether calibration insensitivity survives below 4 bits. The DuQuant note distinguishes massive outliers at the FFN down-projection input (about 1400 in LLaMA2-7B) from ordinary channel outliers; the MoE-input magnitudes plotted here (axis ticks up to 4 to 70, Figs. 1, 4) are the ordinary kind, and EA-SA does nothing about down-projection inputs.
- **SmoothQuant** (`SmoothQuant.md`): Eq. 2 is SmoothQuant's Eq. 4 computed per expert. The concatenation baseline criticised on p.1 corresponds to what that note tags [FROM MEMORY] as the released code's handling of layers sharing an input (one weight maximum across them). EA-SA with the maximum sits at the opposite extreme of the same trade-off (Mathematics, item 4). SmoothQuant's own Mixtral-8x7B number is W8A8 only (3.893 vs FP 3.842, its Table 7), same FP value as here.
- **OmniQuant** (`OmniQuant.md`): cited as the other mergeable-smoothing method (p.3). EAQuant's unified vector is a closed-form rule; OmniQuant learns its scaling by block-wise reconstruction. A learned unified vector shared by router and experts is the obvious variant and is not tried.
- **Atom and QServe** (`Atom-verified.md`, `QServe.md`): earlier W4A4 results on Mixtral-8x7B exist (Atom 4.41 in its Table 4; 4.42 and 4.48 in QServe's Table 2, where QuaRot is NaN on Mixtral). Atom's footnote that one reorder index shared across all experts gives similar accuracy to per-expert indices (Atom-verified note; no numbers there) is the same structural fact as Fig. 2(a) here: outlier channels are common to the experts of a layer. QServe's Table 2 also lists W4A16 g128 AWQ at 4.02 and GPTQ-R at 4.08 on Mixtral, next to EAQuant's 4.03 at 4-16 without grouping.
- **AQLM and SliM-LLM** (`AQLM.md`, `SliMLLM.md`): other 2-bit Mixtral-8x7B numbers. SliM-LLM's Table 11 has GPTQ 16.38 and SliM-LLM 7.44 on WikiText2; MC-MoE's uniform 2-bit row is also 16.38. AQLM reports 4.61 at 1.98 bits against its own FP of 3.46 (different context length, vector quantization, far more calibration data). EAQuant's 5.65 at 2-16 against FP 3.84 (Table 7) is strong for a scalar uniform quantizer and deserves the C4-calibration check that the paper ran only at 4-4 and 3-4. The AQLM note records that the Mixtral gate layer was left unquantized because quantizing it hurt, which agrees with the router-sensitivity premise.
- **Evaluating Quantized LLMs** (`EvaluatingQuantizedLLMs.md`): that note records that keeping the Mixtral gate in FP16 gave no accuracy gain on LAMBADA. That is in tension with the extreme-sensitivity framing here, and consistent with the small router-precision effect in the baseline rows of Table 4. The settings differ (that study is mostly RTN at moderate widths).
- **Calibration notes** (`CalibrationOutliers.md`, `FragCal.md`, `ZipCal.md`): CalibrationOutliers argues that modern LLMs are far less sensitive to the calibration set than OPT; FragCal finds calibration composition matters mainly at 2 bits for iterative methods and is within about 0.1 points at W4, with seed standard deviations of 0.11 to 0.31 points on a ten-task mean and a volume control (128 vs 200 samples) of at most 0.05 points on average. Those results are for weight-only quantization of dense models. Against that background, a +1.09-point gain at W4A4 from EA-CDB alone (Table 9) is large, and it comes with an unmatched volume increase and no seeds. ZipCal lists MoE as untested and FragCal has only a single-task Mixtral probe (ARC-C at W3G128, seed standard deviation 0.30 to 0.39 points); EA-CDB is the first per-expert calibration-coverage result in this project, at the level of evidence described above.
- **QuaRot and TaskStratifiedScaling** (`QuaRot.md`, `TaskStratifiedScaling.md`): the QuaRot note lists MoE as not covered and the TaskStratifiedScaling note leaves MoE to future work. EAQuant does not test whether a fused residual-stream rotation would remove the need for per-layer smoothing in MoE models.
- **Quantization survey** (`QuantizationSurvey.md`): its DeepSeek-V3 deployment example keeps dense parts at W8A8 and MoE experts at W4A8. EAQuant's W8A8 router follows the same practice of protecting the small non-expert parts.
- **Notes that did not exist when this note was written**: MoEQuant, MC-MoE and FlatQuant now have notes (`MoEQuant.md`, `MC-MoE.md`, `FlatQuant.md`) [Verification: all three were added later the same day; nothing in this note draws on them]. There is still no note for MoQa, QuantMoE-Bench or OSTQuant. The MoEQuant and MC-MoE PDFs in the inbox were used here only to trace Table 7.

What this paper adds: a W+A treatment of MoE layers (one smoothing vector for router and experts that still folds into the norm), a router-precision ablation with task accuracy (Table 4), and DuQuant numbers below 4 bits. What it contradicts or qualifies: DuQuant's calibration insensitivity does not fully carry over to W3A4 on an MoE model (Table 11). Its own router-sensitivity framing is stronger than Table 4 shows, and Fig. 6 shows near-zero routing change at the W8A8 router precision used in the main tables for two of the three models (the Mixtral panel is the exception) [Verification]. Its Table 7 ranking does not hold on WikiText2 against the GPTQ rows printed in the source it draws from, though it does on C4 [Verification].

## Open questions and research hooks

1. **Measure routing directly.** Per layer, report top-$k$ set overlap and gate-weight KL between FP and quantized models, with the router at FP16, W8A8, W4A4, W3A4, with and without EA-RCA. Add an oracle run that forces FP routing decisions inside the quantized model; that bounds what any routing-alignment method can gain.
2. **Separate the two sources of misrouting.** Router quantization error versus drift of the router input caused by upstream quantization. Feed an FP router with the quantized stream and a quantized router with the FP stream.
3. **Margin-aware router loss.** Use the sufficient condition $\max_u|\delta_u|<\mu/2$: log the distribution of top-$k$ margins $\mu$ per layer and compare a hinge loss on the $k$ versus $k+1$ boundary with KL-Top at $\alpha=0$ and with MSE alone.
4. **Seeds and paired tests.** Repeat Tables 2, 3, 8 and 9 over several calibration draws with paired bootstrap on evaluation items. Prediction from the numbers above: the differences between operators, KL-Top ratios and r values vanish; the EA-SA effect at W3A4 survives.
5. **Aggregation as a trade-off.** Compare min, concatenation, mean, frequency-weighted, max and a learned unified vector [Verification: the earlier wording equated concatenation with min; by the definitions of Mathematics item 4, $\min_i s^i_j\le s^{cat}_j\le\max_i s^i_j$, so concatenation lies between the two]. For each, log per-expert weight error and activation error, and the fraction of channels where the router term of Eq. 6 binds. Test the prediction that max over-scales the weights of experts with small $s^i_j$.
6. **Matched-budget control for EA-CDB.** Give DuQuant the same number of extra tokens drawn at random, and compare with balanced extra tokens. Report tokens per expert, and plot per-expert quantization error against routed-token count to find how many tokens an expert actually needs.
7. **Near-dead experts.** Define the stopping rule, then compare oversampling with importance reweighting of the tokens already seen and with self-sampled data in the MoEQuant style, at equal budgets.
8. **Which component rescues the low-bit regime.** Run the component ablation at W3A3 and W2A4 on Mixtral-8x7B, where the gain is 9.41 and 13.81 points.
9. **Router at the nominal width.** All main tables keep the router at W8A8; run full EAQuant with the router at W4A4 and W3A4 on all three models.
10. **Fair weight-only comparison.** Re-run GPTQ, MoEQuant and EAQuant with one calibration set (C4 or self-sampled), one quantizer convention and one C4 protocol; add generation tasks. Check the 2-16 Mixtral number with C4 calibration.
11. **Residual-stream view.** Outlier channels are shared across experts and recur across layers (Fig. 2(a)). Test whether a single fused rotation or prefix-token treatment at the residual-stream level makes EA-SA unnecessary, and why QuaRot has no Mixtral entry in QServe's table (NaN there marks an unsupported model or setting, per the QServe note) [Verification: the earlier wording said QuaRot fails on Mixtral].
12. **Combination with error compensation.** DuQuant-style transforms use no reconstruction (DuQuant note; its learned-clipping variant aside). Add GPTQ with gate-weighted Hessians inside the transformed space, or expert-wise mixed precision allocated by routing frequency, and measure what is left of the W3A3 gap.
13. **Error accumulation through routing.** Track the routing flip rate against depth to see whether misrouting compounds across layers or stays local.
14. **Inference cost.** Measure latency of the quantized MoE layer, including DuQuant's online rotations per selected expert, against FP16.
15. **Calibration sensitivity of the baseline below 4 bits.** DuQuant's average moves 1.12 points between WikiText2 and C4 calibration at W3A4 on OLMoE (Table 11) but not at W4A4. Repeat on a dense model and over several draws from each corpus to tell a corpus effect from draw-to-draw noise.

## Reproducibility

- **Code**: repository link on p.1; not inspected. The implementation is an adaptation of the official DuQuant repository (p.5).
- **Stated settings**: models and checkpoints (footnotes pp.5, 13); asymmetric per-channel weights, per-token activations, no grouping (p.5); router W8A8 (captions of Tables 1, 2, 5, 8, 9); $\mathcal{D}_{base}$ = 128 x 4096 tokens of WikiText2 (p.5); r = 2.0 (pp.5, 12); KL-Top ratio 0.00 is the best setting and matches the main-text EA-RCA row (p.12, Tables 4, 8); evaluation sequence length 2048 (p.5).
- **Not stated**: migration strength; aggregation operator used in Table 1; optimizer, steps, learning rate and loss weighting for Eq. 10; weight and activation clipping; whether learned clipping is used; DuQuant rotation and permutation settings; size of $\mathcal{D}_{expert}$, sampling batch size and stopping cap; C4 calibration size; evaluation harness, splits and item counts; router precision in Tables 3, 7, 10, 11; treatment of shared experts; seeds; hardware; quantization time; memory.
- **Runtime**: none reported.
- **Checks done for this note**: all five-task averages and printed deltas in Tables 1-4, 8, 9, 11 reproduce from the printed task scores except the one delta in Table 2 [Verification: three Table 1 averages reproduce only to within 0.01, which rounding of the two-decimal task scores allows: DeepSeek EAQuant 4-4 gives 67.03 against the printed 67.02, Mixtral DuQuant 3-4 gives 69.13 against 69.14, Mixtral EAQuant 2-4 gives 53.39 against 53.40]; Table 10 deltas reproduce; all 64 rows of Table 12 are self-consistent; Table 6 does not reproduce from Table 12 (see above).

## Verification log

Independent fact-check, 2026-12-25. Sources: the page-marked text, the six rendered 3-page chunks (all 16 pages viewed), the embedded figure images of pp.2, 15 and 16 extracted at native resolution, and the x-positions of the Table 2 check marks in the text layer. Cross-checks: `ptq/inbox/text/MoEQuant.txt`, `ptq/inbox/text/MC-MoE.txt` and the project notes named in the Relation section. No web access.

### Claims checked

About 300 discrete statements, plus 1,052 table cells compared by script.

| Part of the note | What was checked | Result |
|---|---|---|
| Header and read coverage (13 statements) | title, authors, affiliations, dates, code link, page and appendix inventory, extraction caveats | all hold; one tag added; one coverage statement wrong (correction 1) |
| Core problem and evidence (about 35) | page references, DuQuant degradation numbers, every Fig. 2(a) bar against the measured bars of Fig. 5, tick ranges of Figs. 1 and 4, legends and axis labels of Figs. 2(b), 2(c), 5, 6, 7 | all hold; Fig. 5 was under-used (addition 1) |
| Mathematics (about 45) | Eqs. 1-13 and the four inline formulas symbol by symbol against the rendered pp.3-5 and 12; the sixteen derivation items; the EA-CDB arithmetic | equations exact; derivations correct; two wordings corrected (corrections 2, 3) |
| Algorithm and setup (about 37) | reconstruction against Secs. 2.2-2.4 and Fig. 3; models, bit widths, router precision per caption, quantizer, calibration, evaluation; the Table 7 trace cell by cell against the MoEQuant and MC-MoE text | all hold |
| Tables 1-4 and 6-12 | 1,052 cells (every decimal-valued cell and the Table 12 IDs) by script against the text layer; integer cells, row labels and the Table 2 check-mark columns by eye and by text-layer position | no transcription error |
| Derived numbers in Results and Ablations (about 80) | deltas, ratios, percentages, counts (4 of 60 cells, 61 of 64, ranks 25 / 27 / 54), the Table 6 recomputation (mean 0.01431 / 0.01183, median 0.0116 / 0.01015, standard deviation 0.0068 / 0.0060) | all reproduce; one overstatement (correction 5) |
| Limitations and internal inconsistencies (about 55) | every page reference and number; whether the paper already answers the criticism; the standard-error estimate (0.50 and 0.70 points recomputed) | eight items corrected or softened (corrections 6-13) |
| Relation, hooks, reproducibility (about 45) | each cited number against the text of the cited project note | all cited numbers hold; four statements corrected (corrections 14-17) |

### Corrections

| # | Location | The note said | The sources show | Page |
|---|---|---|---|---|
| 1 | Read coverage; ledger | The bar heights of Fig. 5 are not recoverable | Fig. 5's six panels are embedded images with integer y-axes and a layer:channel label per bar; all heights were measured, with per-layer sums of 64, 8 and 65 | p.15 |
| 2 | Mathematics, sentence on the Table 3 operators | Only the maximum has a formula; the other two get one clause each | No operator has a formula of its own: Eq. 4 names the maximum as an example, and p.7 gives one clause for each of the three, the maximum's in terms of weights | pp.4, 7 |
| 3 | Mathematics, unified vector, item 5 | Eq. 3 fails in general for averaging operators | Eqs. 3 and 5 are written with an approximate inequality; only the sentence after Eq. 6 is strict | p.4 |
| 4 | Results, Table 7 intro | Fractional widths are average bits of mixed-precision methods, stated as fact | The paper does not explain them; confirmed only for the MCMoE rows through MC-MoE's Table 7 | p.8 |
| 5 | Ablations, Table 4, second bullet | The accuracy gain sits in one task per setting | One task carries 57% to 74% of the summed gain; a second task adds 1.05 to 1.66 points in every setting | p.7 |
| 6 | Limitations 3 | Ablation variants differ by 0.1 to 0.5 points in Tables 3, 8, 9 and the marginal rows of Table 2 | 0.07 to 0.27 for the marginal rows of Table 2; best-to-worst spreads up to 0.63 (Table 3), 0.68 (Table 9) and 0.78 (Table 8) | pp.6, 7, 12, 13 |
| 7 | Limitations 5 | No routing-agreement metric is reported with or without EA-RCA | Figs. 2(b) and 6 plot per-expert routed-token-count differences for quantized routers without EA-RCA; there is nothing after EA-RCA and no token-level metric | pp.2, 16 |
| 8 | Limitations 8 | The W2A4 regime is collapsed for both methods, without qualification | True for the three models of Table 1; on Mixtral-8x22B EAQuant's W2A4 perplexity is 7.07 / 10.72 against FP 2.83 / 6.34, perplexity only | pp.6, 13 |
| 9 | Limitations 9(b) | Only the WikiText2 side of the comparison with the MoEQuant paper's plain GPTQ rows | On C4 all four cells favour EAQuant (9.18 vs 9.39, 7.10 vs 7.67, 10.04 vs 11.66, 7.47 vs 9.12) | p.8; MoEQuant Tables 1 and 9 |
| 10 | Limitations 12 | The all-experts statement is contradicted by Table 12 | Still true of the p.8 sentence; the appendix text itself concedes small increases for a few experts | pp.8, 13 |
| 11 | Limitations 2 | The paper changes the calibration set while objecting to MoEQuant's, without qualification | EA-CDB samples additional real text from the training data instead of generating it; the budget mismatch stands | pp.1, 3, 5 |
| 12 | Limitations 7 | Eqs. 3 and 5 hold only for the maximum | Qualified as strict inequalities, for the reason in row 3 | p.4 |
| 13 | Relation, closing paragraph | The router-sensitivity framing is stronger than Table 4 and Fig. 6 show; the Table 7 ranking does not hold against the source's GPTQ rows | The Mixtral panel of Fig. 6 shows W8A8 changes as large as those at W4A4 and W3A3; the ranking fails on WikiText2 only, not on C4 | pp.8, 16 |
| 14 | Setup, trace header; Relation, last bullet | There are no notes yet for MoEQuant, MC-MoE and FlatQuant | `MoEQuant.md`, `MC-MoE.md` and `FlatQuant.md` now exist; they were written after this note | project files |
| 15 | Hooks, item 5 | min (concatenation) | Concatenation as defined in Mathematics item 4 lies between the minimum and the maximum of the per-expert scales | derivation |
| 16 | Hooks, item 11 | QuaRot fails on Mixtral in QServe's table | The QServe note records NaN as an unsupported model or setting | `QServe.md` |
| 17 | Reproducibility, checks | All five-task averages reproduce except one delta | Three Table 1 averages reproduce only to within 0.01 (67.03 / 67.02, 69.13 / 69.14, 53.39 / 53.40), which rounding allows | p.6 |
| 18 | Header, venue line | ICML-style remark tagged [Mine] only | Not in the PDF; now also tagged FROM MEMORY | p.1 |

Rows 1, 2, 5, 6, 7, 15, 16 and 17 were wrong or overstated as written. Rows 3 and 8 to 13 soften criticisms that the paper partly answers or that were one-sided. Rows 4, 14 and 18 are tagging or staleness.

### Additions

1. Evidence: a Fig. 5 entry. Two token-count columns (All Tokens ≈ 32K, Part Tokens = 256); Fig. 2(a) is a selection from the All Tokens column; measured bars for every layer of the three models; weaker concentration with 256 tokens; Fig. 2(a) shows the most concentrated layers.
2. Evidence, Figs. 1 and 4: token axis (about 256 tokens) and channel axis extents.
3. Evidence, Figs. 2(b) and 6: gridline estimates, including a W8A8 curve on Mixtral-8x7B that is not near zero; Fig. 2(b) is the OLMoE panel of Fig. 6.
4. Evidence, Figs. 2(c) and 7: gridline estimates and the sample size they imply (about 4,096 tokens per corpus).
5. Setup: Table 3's baseline equals the W8A8-router DuQuant rows of Table 1; Tables 6 and 12 state no bit width.
6. Setup, trace table: the plain AWQ rows of the two MoEQuant source tables.
7. Results, Table 1: the paper's +2.52 ARC-E example checked and placed among the 15 W4A4 task cells.
8. Results, Table 10: ratios to FP, router precision not stated, DuQuant's W2A4 value against the smaller models.
9. Ablations, Table 12: largest percentage and absolute reductions; no correlation between reduction and the error before EA-CDB.
10. Limitations 5: the W8A8 routing change on Mixtral-8x7B and the absence of an EA-RCA ablation on that model.
11. Internal inconsistencies: two entries (p.15 against Figs. 2(a) and 5; p.3 against the Mixtral panel of Fig. 6).

### Confirmed without change, worth recording

- The panel titles in the p.2 text layer that are not visible on the page come from clipped parts of the Fig. 1 and Fig. 2 graphics, which also embed the Fig. 4 panels.
- Table 2's check-mark columns: the rows with one mark start at three different x-positions in the text layer, in the order EA-SA, EA-RCA, EA-CDB.
- Table 6 against Table 12: the recomputation in "Internal inconsistencies" reproduces exactly, as does the count of 61 experts with lower error and the 56 obtained with a threshold just above 3.4%.

### Not verified, and why

- Exact curve and surface values in Figs. 1, 2(b), 2(c), 4, 6, 7: not printed. The numbers given for Figs. 6 and 7 are gridline estimates, good to roughly 20 units on the Mixtral panels; the DeepSeek-MoE panel of Fig. 7 was not quantified.
- The sample size and layer behind Figs. 6 and 7, and what the 32K of Fig. 5 counts: not stated in the paper. The 4,096-token reading is an inference from the plots.
- Source of the GPTQ, MoEPTQ and MoQa rows of Table 7: no local copy of a paper that prints them.
- Items tagged [FROM MEMORY] (evaluation-set sizes, WikiText2 training-split size, OSTQuant's KL-Top, the gated-FFN structure of the experts, DeepSeek-MoE-16B's expert layout, the ICML style): no web access. None contradicts the PDF.
- The code repository and arXiv versions 1 and 2: not opened.
- Statements about other project notes were checked against the text of those notes, and for MoEQuant and MC-MoE against the inbox text of the papers, not against the PDFs of the other papers.
- Which pages the first reader re-rendered: a statement about process, not checkable.
