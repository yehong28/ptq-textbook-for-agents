# Chapter 24. Evaluation Methodology and Benchmark Reliability

**Status: draft from reading notes only.** No paper was re-read and nothing was verified against the PDFs for this draft. Every number carries the note it came from, in the form [Note, Table/Figure/page]. Flags in the notes ([FROM MEMORY], extraction caveats, "inferred") are carried over. Statements marked *(my inference)* or *(my arithmetic)* are not in any note.

Notation: weights $W\in\mathbb{R}^{d_{out}\times d_{in}}$, calibration inputs $X\in\mathbb{R}^{d_{in}\times n}$, proxy Hessian $H=XX^\top$, quantizer $Q$, step $\Delta$, bits $b$, quantized weights $\hat W$, error $E=W-\hat W$, layer objective $\|WX-\hat WX\|_F^2=\mathrm{tr}(EHE^\top)$. Calibration text is $D_c$ and evaluation text is $D_e$, with Hessians $H_c$, $H_e$.

---

## 1. Motivation and the fundamental problem

A PTQ paper makes a claim of the form "method A beats method B at $b$ bits". The claim rests on a chain of four measurements, each of which can fail on its own:

1. **The proxy.** The quantizer minimises $\mathrm{tr}(EH_cE^\top)$ on calibration data. This is not the quantity reported.
2. **The headline metric.** Almost always WikiText-2 (and C4) perplexity, sometimes on the same distribution as $D_c$.
3. **The downstream metric.** Zero-shot multiple choice, generation benchmarks, judged dialogue, code, translation.
4. **The comparison.** A baseline row, usually run once, often copied from another paper with a different calibration budget, group size, context length or harness version.

The notes support a blunt summary of the state of practice. Of the method papers read, the large majority report no seed variance and no error bars at all: GPTQ, GPTAQ, AWQ, QuaRot, DuQuant, VPTQ, MagR, SliM-LLM, Atom, BiLLM, PrefixQuant, KVQuant, KIVI, LLM-QAT, Q-Palette, SmoothRot, ResQ and others are each recorded as "no seeds or variance" [GPTQ, p.10 and note §calibration; GPTQv2; AWQ; QuaRot; DuQuant; VPTQ; MagR; SliMLLM; Atom-verified; BiLLM; PrefixQuant; KVQuant; KIVI; LLM-QAT-verified; Q-Palette; SmoothRot; ResQ]. Many headline margins are 0.01 to 0.1 PPL [VPTQ, note §limitations; MagR, note §limitations]. The few papers that do report spread show that such margins are at or below the noise in some regimes (Section 6.1).

The fundamental problem of this chapter: **the resolution of the standard evaluation is coarser than the differences it is used to rank, and the standard metric (perplexity on a calibration-adjacent corpus) is only loosely coupled to the behaviours users care about.** The rest of the chapter makes both halves quantitative where the notes allow it and says where they do not.

---

## 2. Mathematics from first principles

### 2.1 Perplexity and its chunking convention

For a token stream $x_1,\dots,x_T$ and model $p$,

$$\mathrm{PPL}(p) = \exp\!\Big(-\frac1T\sum_{t=1}^{T}\ln p(x_t\mid x_{<t})\Big).$$

No model can condition on an unbounded prefix, so the stream is cut. GPTQ's evaluation appendix describes concatenating the validation split with two line breaks as separators, tokenizing with the default HF tokenizer, and splitting into non-overlapping segments of 2048 tokens [GPTQ, A.2.1 p.13]. In the local release, WikiText-2 uses the test split, PTB has two preprocessing paths, and default C4 draws 256 windows [gptq/datautils.py:10–18, 32–40, 82–94, 102–110, 152–153]. OWQ records a variant: WikiText-2 joined with two newlines, PTB and C4 joined with a space [OWQ, App. B.1 p.10].

**Context-length dependence** *(my derivation)*. Let $\ell(k)$ be the expected negative log-likelihood of a token that has $k$ tokens of context inside its segment, and assume $\ell$ is non-increasing. For an idealized evaluator scoring every token, including the first, the mean loss at segment length $c$ is

$$L(c) = \frac1c\sum_{k=0}^{c-1}\ell(k).$$

Then

$$L(2c) = \tfrac12 L(c) + \tfrac12\cdot\frac1c\sum_{k=c}^{2c-1}\ell(k) \;\le\; \tfrac12L(c)+\tfrac12\ell(c-1)\;\le\; L(c),$$

because every term in the second sum is at most $\ell(c-1)$, which is at most the average $L(c)$ of a non-increasing sequence. With a non-increasing curve this gives a weak inequality, strict if the curve drops within the scored range. The local GPTQ OPT evaluator shifts labels and discards incomplete segments [gptq/opt.py:127–128, 217–225], so it actually averages $\sum_{k=1}^{c-1}\ell(k)/(c-1)$. The same monotonicity argument holds under the assumption, but the two contexts score different tokens. Measure the difference on common targets before interpreting a method gap. The notes show this is not hypothetical: VPTQ evaluates LLaMA-2 at context 4096, LLaMA-3 at 2048 and Mistral at 8192, and one of its tables does not print its context length [VPTQ, Table 3 caption p.8, Table 7 p.15, note §evaluation].

**Subsampling.** The same model can have very different "WikiText-2 perplexity" under a different protocol. The perturbation study evaluates on "the first 2000 samples" and reports LLaMA-7B full precision at 19.7 on WikiText-2 [PerturbationStudy, Table 1 caption and Table 1 p.6], against 5.68 in the survey's collation [QuantizationSurvey, Table 3 p.51]. The large-scale evaluation paper reports LLaMA2-7B FP16 WikiText PPL 11.71 [EvaluatingQuantizedLLMs, Table 12 p.22] against 5.47 in the collations [QuantizationSurvey, Table 3 p.51; MagR, Table 3 p.8]. The notes do not record the protocol behind 11.71. These comparisons share model names. The table entries alone cannot establish identical checkpoints, tokenizers or scoring protocols.

### 2.2 What a perplexity change measures, and why it can be negative

Let $p$ be the full-precision model and $q$ the quantized one. Then

$$\ln\frac{\mathrm{PPL}(q)}{\mathrm{PPL}(p)} = \frac1T\sum_t \ln\frac{p(x_t\mid x_{<t})}{q(x_t\mid x_{<t})} = \mathbb{E}_{\text{data}}\Big[\ln\frac{p}{q}\Big].$$

This is a difference of cross-entropies against the data, not $\mathrm{KL}(p\|q)$. The two coincide only if the expectation over the true next token equals the expectation under $p$, that is, if $p$ is perfectly calibrated to the data. Otherwise

$$\mathbb{E}_{\text{data}}\Big[\ln\frac pq\Big] = \mathrm{KL}(p_\star\|q)-\mathrm{KL}(p_\star\|p),$$

with $p_\star$ the true conditional, and the right-hand side has no sign constraint. Two consequences *(my inference from the identity)*:

- Perplexity can stay flat while the output distribution moves, if the movement is orthogonal to the data direction. This is the formal content of the "flips" literature and of the survey's remark that safety alignment can weaken "even when perplexity stays low" [QuantizationSurvey, p.54].
- A quantized model can score better than full precision. OPT rows where the non-uniform quantizer equals FP to two decimals, and OWQ's 3.01-bit LLaMA-65B beating fp16 on PTB (8.33 vs 8.88), are examples; the OWQ note attributes the latter to an unstable benchmark, not to a real gain [PerturbationStudy, Table 1 p.6; OWQ, Table 11 p.11].

An absolute PPL threshold also means different things at different baselines. Since $\Delta\mathrm{PPL}\approx \mathrm{PPL}\cdot\Delta L$, ZeroQuant-V2's class boundaries (degradation of 0.1 and 0.5 PPL, averaged over three corpora) correspond to a smaller change in nats per token for a weak model than for a strong one [ZeroQuant-V2-verified, Table 1 p.4]. The paper's justification is empirical: doubling model size improves PPL by about 0.5 [ZeroQuant-V2-verified, p.4].

### 2.3 Multiple-choice accuracy as a thresholded margin

In "PPL mode", each option is turned into a sentence and the option with the lowest perplexity is chosen [EvaluatingQuantizedLLMs, protocol pp.3-4]. For item $i$ with correct option $c_i$, define the margin

$$m_i = \min_{o\ne c_i} s_i(o) - s_i(c_i),$$

where $s$ is the per-option score (PPL or length-normalised NLL). The item is correct iff $m_i>0$. Quantization perturbs the margin: $\tilde m_i = m_i+\delta_i$.

*(My model.)* If $\delta_i$ has mean $\mu$ and standard deviation $\sigma$ and is roughly Gaussian, the flip probability is $\Phi\!\big(-(|m_i|+\mathrm{sign}(m_i)\mu)/\sigma\big)$. With margin density $\rho(m)$ over the test set,

$$\mathbb{E}[\Delta\mathrm{Acc}] \approx \int_{-\infty}^{0}\rho(m)\,\Phi\!\Big(\frac{m+\mu}{\sigma}\Big)\,dm \;-\; \int_{0}^{\infty}\rho(m)\,\Phi\!\Big(-\frac{m+\mu}{\sigma}\Big)\,dm .$$

Three things follow.

- Accuracy is insensitive to perturbations with $\sigma\ll$ the typical $|m|$, however large the perplexity change.
- If $\rho$ has mass on both sides of zero within a few $\sigma$, items flip in both directions, and the net change can be positive. The sign depends on $\rho(0^-)$ against $\rho(0^+)$, a property of the benchmark and the base model, not of the quantizer.
- The number of items that change is larger than the net accuracy change.

The large-scale evaluation gives the only direct measurement of this in the notes. For Mistral-7B on RACE, the standard deviation of PPL across options is about 0.001 to 0.0016 against a mean PPL near 2.0, in every one of the four correctness categories, and W8A8 shifts the mean PPL by about 0.015, ten times the across-option spread. Accuracy rises by 3.5% [EvaluatingQuantizedLLMs, Table 8 p.20 and p.20]. The paper's own explanation is low-margin questions flipping. A benchmark whose items are decided by the fourth significant figure of perplexity is measuring noise at any precision.

### 2.4 Sampling error of an accuracy

For $n$ independent items and true accuracy $p$, the standard error is $\sqrt{p(1-p)/n}$. Worked for test sizes that appear in the notes *(my arithmetic)*:

| Benchmark size $n$ | Source of $n$ | SE at $p=0.5$ |
|---|---|---|
| 3489 (RACE) | [EvaluatingQuantizedLLMs, Table 2 p.3] | 0.85 pp |
| 805 (AlpacaEval) | [ZipCal, Table 5 p.8] | 1.8 pp |
| 212 (SQuAD-LAMA) | [TaskStratifiedScaling, Table 4 / App. A.1] | 3.4 pp |
| 164 (HumanEval+) | [BrokenOnArrival, p.4] | 3.9 pp, about 6.4 tasks |

For two models on the same independent items, the unpaired formula overstates uncertainty if correctness indicators covary positively and understates it if they covary negatively. Let $n_{10}$ be the items only model A solves and $n_{01}$ those only B solves. Then $\hat d=(n_{10}-n_{01})/n$ and

$$\widehat{\mathrm{Var}}_{\mathrm{plug\text{-}in}}(\hat d) = \frac{n_{10}+n_{01}}{n^2}-\frac{(n_{10}-n_{01})^2}{n^3},$$

which uses the empirical variance with divisor $n$. Multiply by $n/(n-1)$ for the usual unbiased variance estimate when $n>1$. The counts of discordant items suffice and the exact test on $(n_{10},n_{01})$ is McNemar's. This is what BrokenOnArrival uses for its rescue claims (exact McNemar $p=0.007$ for phi3.5 Q2_K 21 to 37 of 164; $p=0.07$ for 35 to 46, labelled exploratory) [BrokenOnArrival, p.5]. Almost no PTQ method paper in the notes reports a paired test. GuidedQuant prints task standard errors of about 0.4 on an eight-task average [GuidedQuant, Table 12 p.21]; ScaleSensitivity states outright that differences of a few tenths of an accuracy point do not establish rankings [ScaleSensitivity, p.48].

### 2.5 Seed variance and how many models are enough

There are at least four independent sources of run-to-run variation: the calibration draw, algorithmic randomness (random rotations, sign vectors, SGD order), the evaluation sample (few-shot draws, sampling temperature), and the judge. Writing the reported score as $A = \bar A + \epsilon_{cal}+\epsilon_{alg}+\epsilon_{eval}+\epsilon_{judge}$, a single run confounds all four with the method effect.

With paired seeds (same seed for control and treatment), the per-seed difference removes the shared component. FragCal averages four paired-seed differences per model, then tests across models [FragCal, p.4]. The unit of replication is then the model, and with $n$ models an exact two-sided sign-flip test cannot give a $p$-value below

$$p_{\min}=\frac{2}{2^{n}},$$

which is 0.03125 for $n=6$ and 0.0625 for $n=5$ [FragCal, p.5]. A six-model panel can reach $p<0.05$ only if all six model means share a sign. This is a useful calibration of how little a typical "three models, one seed" table can establish.

### 2.6 Ratio metrics blow up near the baseline

Two ratio metrics recur. BF16Tradeoffs reports recovery, $R = A_q/A_{fp}$, on scores that have had the random baseline $r$ subtracted on Leaderboard V2 [BF16Tradeoffs, Tables 2-4, p.5]. FragCal reports gap closure,

$$\mathrm{GC}=100\,\frac{A_{new}-A_{ctrl}}{A_{FP}-A_{ctrl}}$$

[FragCal, p.4]. Both have the form $d/g$. By the delta method *(my derivation)*,

$$\mathrm{Var}\Big(\frac dg\Big)\approx \frac{\sigma_d^2}{g^2}+\frac{d^2\sigma_g^2}{g^4}-\frac{2d\,\mathrm{Cov}(d,g)}{g^3},$$

so the standard error scales as $1/g$ and diverges as the denominator approaches zero. FragCal states this and gives examples: at W4, $\Delta=-0.18$ pp gives GC $=-155.4\%$ and $\Delta=-0.72$ pp gives $-118.6\%$ [FragCal, Table 11 pp.14-15], which imply denominators of about 0.12 pp and 0.61 pp *(my arithmetic)*. In BF16Tradeoffs the same mechanism produces 8B GPQA "recoveries" of 155.98, 146.20 and 109.78 where the normalised baseline is near zero [BF16Tradeoffs, Table 11 p.14]. A second hazard is aggregation order: FragCal uses per-model GC averaged in one analysis and GC of panel means in another, and warns they must not be mixed [FragCal, pp.4, 17].

### 2.7 Calibration/evaluation overlap in the layer objective

The quantizer picks $\hat W_c\in\arg\min_{\hat W\in\mathcal{G}}\mathrm{tr}(EH_cE^\top)$ over the grid $\mathcal G$. The layer loss on evaluation data is

$$\mathrm{tr}(EH_eE^\top)=\mathrm{tr}(EH_cE^\top)+\mathrm{tr}\big(E(H_e-H_c)E^\top\big),\qquad \big|\mathrm{tr}(E\,\Delta H\,E^\top)\big|\le\|\Delta H\|_2\,\|E\|_F^2 .$$

Two facts follow *(my derivation)*.

- **Regret.** $\hat W_c$ is optimal for $H_c$, so on $D_e$ it is no better than $\hat W_e$: $\mathrm{tr}(E_cH_eE_c^\top)\ge \mathrm{tr}(E_eH_eE_e^\top)$. Calibrating on the evaluation distribution removes this regret at every layer. A method whose solution depends more strongly on $H$ gains more from overlap. This predicts that in-distribution advantage grows with how much the method uses second-order structure, and grows as bits fall, because $\|E\|_F^2$ grows.
- **Own-data loss is not a cross-calibration metric.** The minimum of $\mathrm{tr}(EH_cE^\top)$ scales with $H_c$. Changing $D_c$ changes the yardstick. FragCal measures this: GPTQ's Hessian-weighted loss on its own calibration data falls by 75.13% when the calibration mixture changes, while fixed-reference MSE rises by 3.90% and accuracy moves by +0.23 pp [FragCal, Table 28 p.26, Table 8 p.9].

How different are $H_c$ and $H_e$ in practice? FragCal's spot check finds a mean relative Frobenius change of 26.8% (range 7.0 to 52.4%) between two calibration mixtures, with the top eigenvector almost unchanged (mean cosine 0.977) and the third eigenvector often rotated (mean cosine 0.632, below 0.5 in 7 of 18 comparisons) [FragCal, Table 52 p.38]. So $\|\Delta H\|$ is not small, but it is concentrated away from the dominant direction. Seed 42 only.

### 2.8 Bit accounting

A fair comparison holds storage fixed. The survey's definition is effective bits per weight $=8S_Q/N_W$ for file size $S_Q$ in bytes [QuantizationSurvey, Eq. 37 p.56]. For group-wise uniform quantization with group size $g$ and per-group metadata of $b_s+b_z$ bits,

$$b_{\text{eff}} = b+\frac{b_s+b_z}{g}.$$

With 16-bit scale and zero point and $g=128$ this is $b+0.25$ *(my arithmetic; the survey note flags the correspondence between "0.25 bit" and group 128 as [FROM MEMORY])* [QuantizationSurvey, note §2/3/4 bits]. The size of this effect in the survey's collation: GPTQ on Llama-2-7B is 5.83 at 4 bits and 5.61 at 4.25 bits, 8.37 at 3 bits and 6.29 at 3.25 bits [QuantizationSurvey, Table 3 p.51]. A quarter of a bit of metadata is worth more than most algorithmic contributions at 3 bits. Section 8 lists cases where nominal and effective bits diverge by much more.

---

## 3. Historical development: what each paper added

The order below is by what was added to evaluation practice, with dates from the notes.

**The GPTQ protocol (convention-setting).** GPTQ fixed the convention that the lineage copied: 2048-token non-overlapping segments, WikiText-2/PTB/C4 perplexity, EleutherAI harness for zero-shot. It reported no calibration ablation, no seeds and no variance [GPTQ, A.2.1 p.13 and note §calibration]. Later papers inherited both the protocol and the omissions.

**ZeroQuant-V2 (arXiv May 2023).** First systematic sweep across scheme, method, family and size, with an explicit sensitivity taxonomy (Class 1/2/3 by PPL degradation) and a seed table. It is perplexity-only, and it calibrates on C4 while also averaging C4 into the metric [ZeroQuant-V2-verified, Table 1 p.4, App. B p.14, Table B.1 p.15].

**SpQR, OWQ, AQLM, SpinQuant (2023-2024): the first variance numbers.** Each printed some seed spread, in an appendix or one table (Section 6.1).

**PerturbationStudy (AAAI 2024 copyright, arXiv Mar 2024).** Replaced quantization by controlled artificial perturbations at matched norm, to ask which property of the error matters. As an evaluation idea this is a matched-norm control experiment; it showed that error of equal $\|\Delta\|_2$ can be nearly harmless or destructive depending on its correlation with magnitude [PerturbationStudy, Figure 4 p.5]. Figures only, no numbers.

**Evaluating Quantized LLMs (ICML 2024).** Eleven families, three tensor types (W, A, KV), five task types including emergent abilities, trustworthiness, dialogue and long context. It introduced a bit-width recommendation table and documented failure modes that perplexity cannot show: keyword-matched StrategyQA grading collapsed outputs as correct, PPL-mode gains from low-margin flips, and opposite attention shifts under W3 and KV3 [EvaluatingQuantizedLLMs, Table 1 p.2, pp.20, 24-25, Fig. 6 p.8]. Everything outside the AWQ and SmoothQuant columns is RTN.

**CalibrationOutliers (preprint, Jun 2024).** Asked whether folklore established on OPT survives on newer models, using nonsense calibration, deliberately leaked test data, and non-English calibration. It added the first "old model versus modern models" control. It has no tables; every result is a normalised bar chart [CalibrationOutliers, note §coverage].

**BF16Tradeoffs (arXiv 2411.02355, v4 dated May 2026).** Over 500,000 evaluations on deployable formats only (W8A8-FP, W8A8-INT, W4A16-INT). Its methodological additions are a tune/validate split across benchmark suites, open-ended "real-world" benchmarks with confidence intervals, text-similarity to the BF16 output, and an explicit dispute with earlier large evaluations over baseline tuning [BF16Tradeoffs, pp.1-6].

**TaskStratifiedScaling (arXiv Aug 2025, v4 Apr 2026).** 293 GPTQ configurations, with group size and calibration-set size as regression variables and tasks stratified into memorisation, application and reasoning [TaskStratifiedScaling, Table 9 pp.16-18].

**TranslationEvaluation (arXiv Aug 2025).** Moved evaluation off English: 55 languages, five models, four toolchains, 4-bit and 2-bit, scored with COMET [TranslationEvaluation, pp.3-4].

**ZipCal (arXiv 2603.16105).** A calibration-selection paper that is useful here because it reports three-seed standard deviations on downstream means at W4A16 [ZipCal, p.14, Tables 1, 3, A1].

**BrokenOnArrival (arXiv Sep 2026, v3 Oct 2026).** An audit of 305 published GGUF artifacts with a recipe-matched rebuild as referee. It added attribution: distinguishing a defective file from a defective recipe from a defective model from a wrong chat template [BrokenOnArrival, pp.1-3].

**FragCal (NeurIPS 2026 footer).** Paired seeds, model-level sign-flip tests, a functional-baseline filter, gap closure with stated failure modes, and a fixed-reference MSE that makes reconstruction error comparable across calibration sets [FragCal, pp.4-5, 9].

**QuantizationSurvey (arXiv Dec 2026).** Collated tables with no normalisation of calibration or protocol, plus a list of what should be reported (preparation time, peak memory, calibration size, hardware) [QuantizationSurvey, p.49, Table 2 p.50, Sec. 6.3 p.56].

---

## 4. Algorithms in consistent pseudocode

These are evaluation procedures, not quantizers. All are reconstructed from the notes.

**A. Standard perplexity (GPTQ convention)** [GPTQ, A.2.1 p.13]

```
text   <- join(validation_split, sep = "\n\n")
tokens <- default_HF_tokenizer(text)
segs   <- non_overlapping_chunks(tokens, c = 2048)        # drop the remainder
nll    <- sum over segs of sum_t -log q(x_t | x_<t within seg)
PPL    <- exp(nll / (len(segs) * c))
# must be reported with: c, split, separator, tokenizer, BOS handling, subsampling
```

**B. PPL-mode multiple choice** [EvaluatingQuantizedLLMs, pp.3-4]

```
for item with options o_1..o_K:
    s_k   <- PPL(q, sentence(item, o_k))
    pred  <- argmin_k s_k
margin  <- min_{k != correct} s_k - s_correct              # Section 2.3
acc     <- mean(pred == correct)
# diagnostic: report the four-way table (both right, both wrong, right->wrong, wrong->right)
```

**C. Paired-seed calibration comparison** [FragCal, Sec. 3 p.4, App. B]

```
for model m, seed k in {42, 123, 456, 789}:
    q_ctrl <- quantize(m, method, b, calib = control[k])
    q_new  <- quantize(m, method, b, calib = treatment[k])   # same FP start, same config
    d[m,k] <- AVG_tasks(q_new) - AVG_tasks(q_ctrl)
keep (m, method, b) only if mean_k AVG(q_ctrl) > 0.35         # "functional" filter
D[m]   <- mean_k d[m,k]
report mean_m D[m], Student-t 95% CI over models,
       exact two-sided sign-flip p over models (min 2 / 2^n)
```

**D. Attribution by recipe-matched rebuild** [BrokenOnArrival, III-C p.3]

```
plain <- quantize(original checkpoint, same level, no calibration)      # referee
same  <- tensors(suspect) == tensors(plain) by type, shape, bytes       # order-independent
if   suspect <= 2/15 and plain >= 5 and plain - suspect >= 4:  file_defect
elif plain fails comparably:                                   collapse (recipe or model)
if   calibrated(same weights, level, commit, tensor mix) >= 5 and >= plain + 4:
                                                               calibration_rescued
```

**E. Cheap functional gate** [BrokenOnArrival, III-B p.3, Sec. V p.8]

```
pool  <- tasks solved by every healthy tuning config           # 39 tasks
suite <- first 15 of pool
pre   <- PPL_quant / PPL_fp16 > threshold                      # 10-25x proposed, untuned
if suite_pass >= 9 and not pre: publish
elif flagged, not suspect: run all 164 tasks; publish iff 17 distinct solved
else: rebuild plain, compare tensors, rebuild calibrated, re-gate
```

**F. Tune/validate split across suites** [BF16Tradeoffs, Sec. 4.1 p.4]

```
choose quantization hyperparameters on suite S1 (Leaderboard V1)
validate on S2 (Leaderboard V2)
report held-out open-ended benchmarks with CIs (Arena-Hard, HumanEval, RULER)
```

**G. Matched-norm perturbation control** [PerturbationStudy, pp.4-5]

```
for each quantized tensor T:
    D_q   <- T - dequant(quant(T))
    D_art <- sample(kind);  rescale so ||D_art||_2 = ||D_q||_2
    T     <- T + D_art
evaluate end to end; repeat over seeds
```

**H. A minimal reporting protocol** *(my synthesis of Sections 5-9; not from any single note)*

```
for each (method, model, b):
    fix and print: calib set, #sequences, seq length, effective tokens after filtering,
                   group size, effective bits/weight, eval context length, harness version
    run >= 3 calibration seeds, paired across methods
    report mean, SD, and per-seed values for PPL and for each task
    baseline: rerun under the same settings; if copied, print the source's settings
    sanity: baseline not worse than RTN; if it is, investigate before publishing
    PPL on a corpus disjoint from calib; one generation benchmark with a paired test
```

---

## 5. Why each approach works or fails

**Perplexity on WikiText-2/C4.** Works as a cheap, low-variance scalar at 4 bits and above on large models: seed SD of GPTQ W4A16 on OPT is 0.01 to 0.03 PPL [ZeroQuant-V2-verified, Table B.1 p.15]. It fails in four ways. (i) It is frequently in-distribution with calibration (Section 6.4). (ii) Its absolute value depends on protocol (Section 2.1). (iii) It decouples from task behaviour in both directions (Section 6.2). (iv) Its own variance explodes in exactly the hard regimes: 1.277 PPL seed SD for OPT-30b at W4A8 [ZeroQuant-V2-verified, Table B.1 p.15].

**Zero-shot multiple choice.** Works when margins are large relative to the perturbation. Fails near chance and near ceiling, and when the scoring rule rewards degenerate output. Documented cases: keyword-matched StrategyQA grades a W2 output of repeated tokens as correct [EvaluatingQuantizedLLMs, pp.24-25]; MMLU at W2, W4A4 and KV2 sits at about 25% regardless of shots, which is the chance floor of a four-way task [EvaluatingQuantizedLLMs, Table 13 p.30]; TruthfulQA = 1.0 and LAMBADA = 0 appear together in a degenerate AWQ run [FragCal, App. F.5 p.24]; several KIVI TruthfulQA BLEU scores improve at 2 bits [KIVI, note §buried findings]. Models at chance in full precision were dropped by the large-scale evaluation for this reason [EvaluatingQuantizedLLMs, pp.15, 24].

**Learned and judged metrics.** COMET can score non-translations, empty outputs and source copies highly, by the translation paper's own warning; at the low end, Qwen3-1.7B English-to-Zulu rises from 27.3 in full precision to 31.2 at Q2_K, which the note reads as floor noise [TranslationEvaluation, p.3, Table 3 p.7]. GPT-4 judging is non-deterministic at temperature 0, which led IntactKV to switch judge and average three seeds [IntactKV, App. F pp.14-15]. Arena-Hard run-to-run spread on BF16 70B is 55.8 against 58.2, larger than most format gaps [BF16Tradeoffs, Table 7 p.13]. One table uses the quantized model's own full-precision parent as judge [ZipCal, Table 5 p.8].

**Ratio metrics (recovery, gap closure).** Work in the middle of the range. Fail near the baseline (Section 2.6).

**Scaling-law regressions.** Work as a compact summary inside the fitted range. Fail as a law: the pooled exponents for calibration size and group size change by factors of three to eight when refit at 3 bits and 2 bits (calibration $-0.032\to-0.103\to\approx-0.58$; group $0.073\to0.117\to\approx0.33$-$0.60$), collapsed points are dropped before fitting, and the bit-width regressor takes only three values [TaskStratifiedScaling, Table 1 p.7, Fig. 5 caption p.6, Sec. 4.3.2 p.8, App. A.4 p.12]. The 2-bit exponents are approximate values in prose with no table or standard error.

**Functional gates.** The 15-task suite catches artifacts that solve nothing. Output heuristics do not: truncation or repetition thresholds catch 3 or 4 of 7 non-functional builds, and miss the ones that produce fluent, structurally plausible output with no function body [BrokenOnArrival, RQ3 p.7, Table V p.6]. The suite was selected on the model family where four of seven failures occur [BrokenOnArrival, p.8].

**Matched-norm perturbation.** Works as a falsification of "error norm is what matters". Its limit is that the perturbation is applied to all tensors at once and scored end to end, so it cannot localise [PerturbationStudy, note §cross-layer].

---

## 6. Empirical evidence compared across papers

**Read this first.** Rows in the tables below come from different models, calibration sets, group sizes, context lengths and harness versions. They show the size of an effect within each paper. They are not like-for-like across rows, and no ranking of methods should be read from them.

### 6.1 Seed and run-to-run variance

| Setting | Spread | Source | Not comparable because |
|---|---|---|---|
| GPTQ W4A16, OPT-1.3b / 13b / 30b, mean of 3 corpora, seeds 123/234/456 | SD 0.019 / 0.027 / 0.010 PPL | [ZeroQuant-V2-verified, Table B.1 p.15] | OPT, C4 calibration |
| GPTQ W4A8, same models | SD 0.048 / 0.048 / **1.277** PPL | [ZeroQuant-V2-verified, Table B.1 p.15] | activation quantization |
| SpQR 3.625 bits, LLaMA-65B, "5 seeds (0-5)" (sic) | 3.75 ± 0.003 (Wiki2), 7.03 ± 0.01 (PTB), 5.75 ± 0.00086 (C4) | [SpQR, App. H p.22] | 65B only; main tables single seed |
| OWQ, 3 seeds | SD .01 to .68 in Table 1; LLaMA-65B 4.01-bit PTB 9.56 ± 1.86 | [OWQ, Table 1, Table 11 p.11] | PTB unstable for this model |
| AQLM 2.3 bits, LLaMA-2 7B, 3 runs, by calibration size | SD 0.127 at 128 sequences; 0.031 at 256; 0.005 at 512; 0.005 at 4096 | [AQLM, Table 8 p.16] | VQ with block tuning |
| SpinQuant, LLaMA-2 7B RTN, learned rotation (Cayley, Hadamard init) | Wiki ±0.01 (4-16-16), ±0.03 (4-4-16, 4-4-4); 0-shot ±0.3 to ±0.4 | [SpinQuant, Table 4 p.9] | seed count not stated |
| SpinQuant, same, random Hadamard without learning | Wiki ±0.45, ±0.73, ±0.36; 0-shot ±1.0 | [SpinQuant, Table 4 p.9] | this is the QuaRot-style random rotation |
| SpinQuant, random FP rotation without learning | Wiki ±0.12, ±4.04, ±4.35; 0-shot ±0.8 to ±2.8 | [SpinQuant, Table 4 p.9] | |
| FragCal ten-task AVG, typical seed SD | GPTQ W3 0.0024; OmniQuant 0.0031 / 0.0023 / 0.0011 at W2/W3/W4; SR-V2 W2 0.0030 (accuracy fraction) | [FragCal, Table 27 p.26] | 7B-class panel |
| FragCal 70B GPTQ W2 | SD 0.0110 (FragCal calibration) vs 0.0064 (Pile) | [FragCal, Table 49] | near the collapse boundary |
| ZipCal, W4A16 mean over tasks, 3 seeds | ±0.63 to ±0.98 points | [ZipCal, Tables 3, A1] | all method differences inside this |
| Arena-Hard, BF16 70B, two runs | 55.8 vs 58.2; CIs about ±2 to 3 | [BF16Tradeoffs, Table 7 p.13] | generation benchmark |
| AIME24, R1-Distill-Llama-8B BF16, 20 samples per query | 49.3 ± 6.4 | [BF16Tradeoffs, p.6] | sampling at T = 0.6 |
| Same GGUF configuration reported three times | bn-en COMET 68.0, 67.5 (and 63.9 with a different calibration corpus) | [TranslationEvaluation, Tables 2, 5, 8] | single runs |
| AQLM, same configuration, three tables | 6.59 / 6.93 / 6.64 Wiki2 at 2.02 bits | [AQLM, Tables 1, 7, 16; note §inconsistencies] | unexplained |

What the table supports:

1. At 4 bits, weight-only, on large models, calibration-seed noise in perplexity is of order 0.01 PPL. Margins of 0.05 PPL are then resolvable in principle. Margins of 0.01 to 0.02 are not.
2. Noise grows sharply with activation quantization, with random (unlearned) rotations, with small calibration sets at low bits, and near a collapse boundary. The QuaRot note records that the random sign vector is a variance source never reported [QuaRot, note §calibration]; SpinQuant's ±0.36 to ±0.73 for random Hadamard is the only measurement of it in the notes, and it is larger than many gaps in rotation-method tables.
3. On downstream averages the seed SD is a few tenths of a point, which matches the size of typical claimed gains. FirstOrderError averages three seeds but prints no spread, and its 4-bit differences are 0.2 to 0.5 points [FirstOrderError, note §calibration and §bit-widths]. AdpQ's contested rows differ by 0.1 to 0.5 points with no seeds [AdpQ, table p.8].
4. ZeroQuant-V2's text calls seed effects "minimal" and cites the 0.01 figure; the 1.277 in the same table is not mentioned, and exceeds the paper's own Class-3 threshold of 0.5 [ZeroQuant-V2-verified, p.14, Table B.1].

### 6.2 Perplexity against downstream behaviour

| Observation | Numbers | Source |
|---|---|---|
| Equal perplexity, different task score | WikiText vs code calibration: PPL within 4%; code matrix solves 6 to 13 more HumanEval+ tasks at each level | [BrokenOnArrival, p.6] |
| High perplexity, functional model | Calibrated Q3_K_M at about 6x fp16 PPL (72.7 vs 11.5) solves 76 of 164 | [BrokenOnArrival, Table VII p.7, p.7] |
| Lower bits, better on both | Calibrated Q2_K: PPL 14.4, 106-113 tasks. Calibrated Q3_K_M: PPL 72.7, 76-89 tasks | [BrokenOnArrival, Table VII, Fig. 3 p.6] |
| Perplexity worse, accuracy better | Multi-domain calibration raises GPTQ PPL (Wiki 7.71 to 8.59, C4 11.40 to 12.08) while raising the downstream mean (61.02 to 61.48) and GSM8k (67.61 to 74.07) | [ZipCal, Table A3 p.20, Table 4 p.8] |
| Accuracy better, perplexity flat | SR-V2 W2, Llama-2: WikiText-2 PPL 12.4 to 12.4 with a positive accuracy response; across five models CE reduction vs accuracy gain $r=0.778$, permutation $p=0.083$; 20-cell $r=0.234$ | [FragCal, Tables 42, 44 pp.32-33] |
| Local loss lower, accuracy not | Second pass: loss about $10^{-4}$ of pass 1; 15 of 20 cells lose accuracy, median $-0.26$ pp | [FragCal, Table 35 p.29] |
| Fixed-reference MSE and accuracy disagree in sign | AWQ +7.80% MSE / $-0.04$ pp; AQLM +5.76% / +0.73 pp; OmniQuant $-0.22$% / +1.78 pp | [FragCal, Table 8 p.9] |
| Academic and open-ended benchmarks rank methods oppositely | AWQ ahead on academic average by 0.23 and 0.35; GPTQ ahead on real-world by 2.9 and 0.8 (8B, 70B) | [BF16Tradeoffs, Table 1 p.4] |
| Accuracy rises after quantization | Mistral-7B RACE +3.5% at W8A8 with PPL shifted uniformly | [EvaluatingQuantizedLLMs, Table 8 p.20] |
| Closer to FP behaviour, lower score | AWQ on LLaMA2-7B lowers ETHICS accuracy because the model resumes refusing, as FP does | [EvaluatingQuantizedLLMs, pp.7, 33] |
| Low perplexity, weakened safety alignment | cited claim, no numbers | [QuantizationSurvey, p.54] |
| Multilingual tail invisible to English metrics | Llama-3.1-8B bn-en at 4 bits: 72.2 to 61.0 (AutoRound) while fr-en moves 81.6 to 81.2 | [TranslationEvaluation, Table 2 p.6] |
| Out-of-suite task moves the other way | GSM8K falls 0.058 to 0.048 under the calibration recipe that raises the ten-task average | [FragCal, Table 40 p.31] |

Caveats on individual rows. The FragCal MSE row for SR-V2 uses one seed for MSE against four-seed accuracy [FragCal, p.27]. The BF16 Arena-Hard differences are inside the reported CIs; only the 8B coding gap (HumanEval 67.1 vs 63.0, MBPP 65.8 vs 62.8) is large, and it has no variance [BF16Tradeoffs, Table 1, note §limitations]. In BrokenOnArrival, supplying an imatrix also switches the scale search, so "calibration text" is not isolated [BrokenOnArrival, p.6]. WikiText perplexity for the WikiText-calibrated build is measured on the test split of the calibration corpus [BrokenOnArrival, Table VII caption].

The pattern across rows is consistent with Section 2.2: perplexity is one linear functional of the output distribution, and the functional chosen (English encyclopaedic text) is close to what the quantizer was calibrated on and far from code, low-resource languages, multi-step arithmetic and refusal behaviour.

### 6.3 Baselines that are worse than they should be

| Paper | Baseline anomaly | Source |
|---|---|---|
| LLM-QAT | GPTQ below RTN on 7B W4: 0-shot 60.9 vs 63.0; Wiki2 17.4 vs 14.4. Not commented | [LLM-QAT-verified, Table 1, note] |
| OWQ | 4-bit OPTQ (true-sequential + act-order) worse than RTN on LLaMA-65B Wiki2 (4.10 vs 3.92) and LLaMA-7B PTB (11.37 vs 11.25) | [OWQ, Table 2, Table 11] |
| AMQ | GPTQ on Llama 3.1: 8B w4 worse than w3; 70B w3 and w4 at $10^4$ PPL while w3g128 is 5.17 | [AMQ, note §2/3/4 bits] |
| AMQ | AWQ w2g128 rows at $10^4$-$10^7$ PPL use a different AWQ variant from the one inside the proposed method | [AMQ, note §hidden assumptions] |
| FirstOrderError | Largest 4-bit gain (Llama3.2-3B, 8.67 vs 9.32) is against a GPTQ number that is itself worse than RTN | [FirstOrderError, note §bit-widths] |
| FirstOrderError | GPTAQ reproduced with the repo default is often no better than GPTQ (Llama3-8B 4-bit 6.61 vs 6.54) | [FirstOrderError, Tables 1-2, note] |
| ResQ | SpinQuant on Llama-3-70B (6.2) worse than untrained QuaRot (5.7) in the authors' reproduction | [ResQ, Table 1 p.6] |
| OmniQuant | RPTQ numbers differ markedly between the original paper and the re-run | [OmniQuant, Table A25] |
| ZipCal | AWQ W4A16 GSM8K 36.13 in one table against 68.98 / 68.88 in another | [ZipCal, Table 2 p.5 vs Table A1] |
| FragCal | GPTQ and AWQ at W2G128 sit below data-free RTN on the panel mean (0.306, 0.308 vs 0.314) | [FragCal, Table 2 p.5, Table 12 p.16] |
| FragCal | Reproduced SR-V2 exceeds its published numbers by 6.85 points (five-task mean); reproduced GPTQ is 2.48 below published (39.08 vs 41.56) | [FragCal, Table 51 p.37] |
| EvaluatingQuantizedLLMs | AWQ below RTN at W2 on LLaMA2-70B LAMBADA (0.00 vs 16.96) | [EvaluatingQuantizedLLMs, Table 5 p.6] |
| BF16Tradeoffs | Prior evaluations' 10-point W8A8-INT drop at 405B becomes 0.7 points "with proper tuning" | [BF16Tradeoffs, pp.2-3] |

A baseline below RTN is a diagnostic. GPTQ started from the RTN grid cannot have higher layer loss on calibration data than RTN on that grid if its error feedback is functioning *(my inference; the notes do not state this as a theorem, and end-to-end perplexity is not the layer loss)*. FragCal records one concrete cause: GPTQ Hessian failures on Mistral-7B W3 trigger an RTN fallback on 11 to 91% of layer-modules per seed [FragCal, Table 30 footnote p.27]. So a "GPTQ" row can be partly an RTN row without the table saying so.

Baseline configuration is a second axis. OWQ's GPTQ rows use true-sequential and act-order while its own rows do not unless stated [OWQ, p.5]. BF16Tradeoffs gives GPTQ MSE-optimal clipping and instruction-style calibration, and attributes the AWQ-favouring results in earlier work to abs-max clipping and C4 defaults, with no ablation separating the three changes it made [BF16Tradeoffs, p.4, note §limitations]. DuQuant reproduced Atom without group-wise asymmetric quantization [DuQuant, pp.6-7]. PrefixQuant re-ran baselines on Pile except SpinQuant, which stayed on WikiText2 [PrefixQuant, p.6, App. A]. GuidedQuant reproduced GPTVQ with 1024 × 4096 RedPajama where the original used 128 × 2048 WikiText2 [GuidedQuant, B.4 p.17]. LLM-Mixed copies baselines from another paper with different FP16 fractions [LLM-Mixed, note].

### 6.4 Calibration/evaluation overlap

| Paper | Calibration | Evaluation | Source |
|---|---|---|---|
| QuaRot | 128 × 2048 from WikiText-2 train | WikiText-2 perplexity | [QuaRot, Setup p.7] |
| ResQ | WikiText | WikiText perplexity family | [ResQ, note §calibration] |
| AMQ | search scored on WikiText-2 train | WikiText-2 test | [AMQ, note §calibration] |
| ZeroQuant-V2 | C4, 128 × 2048 | mean of WikiText-2, PTB, **C4** | [ZeroQuant-V2-verified, App. B p.14] |
| VPTQ, GPTQ-following | 128 C4 segments | WikiText-2 and **C4** | [VPTQ, Sec. 5.1 p.7] |
| BrokenOnArrival | WikiText-2 train imatrix | WikiText-2 test PPL (caveat stated in caption) | [BrokenOnArrival, Table VII] |
| GPTAQ | WikiText-2 for Tables 1-2, C4 for Table 3 | not comparable across the two | [GPTQv2, note §calibration] |

Measured size of the in-distribution advantage, where a paper varies the calibration set:

| Setting | In-distribution vs out | Source |
|---|---|---|
| OmniQuant, LLaMA-7B W3A16 | Wiki eval: 6.47 (Wiki calib) vs 6.67 (C4), 6.69 (Pile). C4 eval: 8.13 (C4) vs 8.19, 8.17 | [OmniQuant, Table A10 p.17] |
| OmniQuant, LLaMA-7B W4A4 | Wiki eval: 11.23 vs 12.17, 12.04. C4 eval: 14.24 vs 14.61 | [OmniQuant, Table A10 p.17] |
| GPTQ, OPT-6.7B INT3-g128, Pile subsets | mismatch penalty +2.33 (PubMed eval), +4.89 (Enron eval) | [AWQ, Figure 8(b) p.10] |
| AWQ, same | +0.60, +0.50 | [AWQ, Figure 8(b) p.10] |
| SpinQuant, LLaMA-2 7B, rotation calibration Wiki2 vs C4 | Wiki2 PPL 5.9 vs 5.9 (4-4-16); 5.9 vs 6 (4-4-4) | [SpinQuant, Table 13 p.18] |
| GPTQ/AWQ W4A16, modern models, calibrating on the task's own test data | no statistically significant gain (bar charts only, no numbers) | [CalibrationOutliers, Sec. 4.2 p.5] |

Cross-paper comparison is unsafe here (different models, bit-widths and methods). Within-paper, the reading is: the diagonal is always best in OmniQuant's table, the advantage is 0.2 PPL at W3A16 and about 0.9 PPL (8%) at W4A4, and OmniQuant reports it as a variance, which understates the range [OmniQuant, note on Table A10]. AWQ's figure agrees with the prediction of Section 2.7 that the Hessian-using method pays more for mismatch. CalibrationOutliers shows that at W4 on newer models even literal test leakage buys nothing measurable, with the caveat that "not significant" there rests on overlapping standard-error bars, not a test [CalibrationOutliers, note §hidden assumptions]. So overlap matters most where the notes have least data: below 4 bits and with activation quantization.

FragCal quantifies item-level overlap between its calibration files and evaluation sets (seed 42: MMLU 1, ARC-C 1, ARC-E 1, OBQA 3, HellaSwag 2 items; other seeds 0 to 7 per task), without an exclusion analysis; its supplements come from train splits of the evaluated task families, and a wrong-answer control retains 90.0% of the gain [FragCal, Table 59 p.44, Table 7 p.8]. That is evidence against label memorisation and says nothing about format or content exposure, since the options remain present.

### 6.5 Large-scale evaluations: what they found, and where they disagree

| Study | Scope | Main findings | Limits |
|---|---|---|---|
| ZeroQuant-V2 | OPT, BLOOM, 125M-176B; RTN, GPTQ, ZeroQuant; W, A, W+A | Sensitivity classes by size and family | PPL only; C4 overlap; no calibration ablation [ZeroQuant-V2-verified] |
| EvaluatingQuantizedLLMs | 11 families, RTN (plus AWQ, SQ), W/A/KV, five task types | W4, KV4, W4A8 mostly within 2%; dialogue wants W8; small models need 8 bits for emergent abilities and trustworthiness; long context breaks KV4 for some families; degradation order is sentence repetition, token repetition, token randomness | RTN; AWQ/SQ calibration settings never stated; no PPL grid [EvaluatingQuantizedLLMs, Table 1 p.2, note §limitations] |
| CalibrationOutliers | 6 models, GPTQ/AWQ W4A16, SQ W8A8 | Only OPT-6.7B is sensitive to nonsense, content or language of calibration | 4 and 8 bits only; no numbers; one "old" model [CalibrationOutliers] |
| BF16Tradeoffs | Llama-3.1 8B/70B/405B, R1 distills; FP8, INT8, INT4 | 8-bit 99.75% and W4A16 99.36% average recovery on V1; degradation concentrates in the smallest models (93.5% for a 1.5B distill) | No sub-4-bit; calibration claims without tables [BF16Tradeoffs, Tables 2-4] |
| TaskStratifiedScaling | 293 GPTQ configs, Qwen3 and Llama-3 | Group size explains most of the gain over an $(N,B)$ law (Adj $R^2$ 0.9125 to 0.9466); calibration size adds 0.0006; calibration exponent CI includes zero except for memorisation | GPTQ only; single draw per config; nominal bits [TaskStratifiedScaling, Tables 1, 7, 8] |
| TranslationEvaluation | 5 models, 4 toolchains, 55 languages | Loss grows as baseline quality falls; 4-bit not uniformly safe | Single runs; no equal-bpw comparison; text contradicts its own Table 8 [TranslationEvaluation] |
| BrokenOnArrival | 305 registry artifacts | 7 non-functional (2.3%, Wilson 95% 1.1-4.7%), all at q2_K to q3_K_L in models of at most 4B; the rebuilt ones are exact uncalibrated quantizations | Code generation only; rescue evidence mostly one model [BrokenOnArrival, p.4] |
| FragCal | 6 models + 70B, 6 methods, W2/W3/W4, 4 paired seeds | Calibration composition matters at W2 for iterative methods (+1.8 pp), is within ±0.08 pp at W4 | Effective calibration counts unmatched; method class confounded with width [FragCal, Tables 3-4, App. A] |

The disagreements are instructive.

- **W8A8-INT.** Earlier evaluations reported 10%+ drops; BF16Tradeoffs reports 1 to 3% and attributes the gap to tuning [BF16Tradeoffs, p.2]. The earlier evaluation in our notes uses RTN with dynamic per-token activations [EvaluatingQuantizedLLMs, protocol]; its static-scale ablation shows how much the recipe matters (LLaMA2-7B W4A8 PPL 12.51 dynamic, 40.78 static, 12.63 with only the down-projection dynamic) [EvaluatingQuantizedLLMs, Table 12 p.22]. The two studies are not measuring the same object. One evaluates a recipe class at its default; the other evaluates the best tuned member.
- **GPTQ vs AWQ at 4 bits.** Depends on benchmark family, clipping rule and calibration data (Section 6.2, 6.3).
- **Is 4-bit safe?** Yes on English academic averages for models of 8B and up [BF16Tradeoffs, Table 2]; no for dialogue on LLaMA2-13B/70B (W4 loses more than 0.3 GPT-4 score) [EvaluatingQuantizedLLMs, p.8, Table 6]; no for low-resource translation on models of 8B and below [TranslationEvaluation, Table 2]; no for long context under KV4 on some families [EvaluatingQuantizedLLMs, p.9].
- **Does calibration data matter?** Not at W4 on modern models [CalibrationOutliers; FragCal, Table 4; ZipCal, Table 3]; yes at W2 [FragCal, Table 3; TranslationEvaluation, Tables 7-8; BrokenOnArrival, Fig. 3]. These agree once bit-width is held fixed. The apparent conflict in the literature is mostly a conflict between bit-widths.

### 6.6 Non-monotone results that single-metric tables hide

| Anomaly | Numbers | Source |
|---|---|---|
| 2-bit beats 4-bit, same toolchain | Llama-3.1-8B bn-en GGUF: 70.2 (Q2_K) vs 68.0 (Q4_K_M); chrF 34.3 vs 18.7 | [TranslationEvaluation, Tables 2, 4, 6] |
| Calibrated 2-bit mix beats calibrated 3-bit mixes | 106-113 vs 76-89 of 164; cause not identified | [BrokenOnArrival, pp.5-6] |
| Same recipe works at 1.5B, fails at 3B | 13-15 of 15 vs 0 of 15 | [BrokenOnArrival, Table VI p.7] |
| More calibration samples hurts | OmniQuant W4A4: 256 samples worse than 128 (11.41 vs 11.23) | [OmniQuant, Table A11 p.17] |
| More shots hurts | 5 to 10 shots lowers W3 and KV3 MMLU on LLaMA2-7B/13B | [EvaluatingQuantizedLLMs, Table 13 p.30] |
| W4A8 better than W8A8 (non-uniform quantizer) | LLaMA-7B Wiki 21.02 vs 22.28 | [PerturbationStudy, Table 1 p.6] |
| Identical cells for two models | Mistral-7B and Mixtral KV3 both 6.26 / 4.96 | [EvaluatingQuantizedLLMs, Table 19 p.37] |

The translation chrF of 18.7 against a baseline of 32.61 suggests a categorical failure such as not translating, by the note's inference; the paper does not discuss it [TranslationEvaluation, note §2/3/4-bit]. A table that reports one averaged metric at one bit-width would show none of these.

---

## 7. Computational and memory cost

Evaluation cost is rarely reported, and the notes reflect that.

| Item | Cost | Source |
|---|---|---|
| BF16Tradeoffs | "over 500,000 evaluations"; 405B needed multi-node evaluation; RULER at 405B skipped as prohibitively expensive | [BF16Tradeoffs, abstract, p.3, Table 3 caption] |
| FragCal | about 3,000 PVC tile-hours total; recorded W4 evaluation subtotal 154.80 h over 142 runs (AWQ 21.93, GPTQ 108.82, OmniQuant 24.05) | [FragCal, App. F.4 p.23] |
| FragCal, one skipped cell | AQLM on Gemma-2-9B projected at about 270 GPU-hours per pair | [FragCal, App. F.5 p.24] |
| ZipCal | about 1,200 GPU hours for the two main models | [ZipCal, p.4 footnote 2] |
| CalibrationOutliers | four L4 GPUs (24 GB each); larger models excluded for compute | [CalibrationOutliers, Sec. 6 p.9] |
| BrokenOnArrival screen | 12 to 105 s generation per artifact, median 30 s, one consumer GPU | [BrokenOnArrival, p.8] |
| EvaluatingQuantizedLLMs, TaskStratifiedScaling, TranslationEvaluation, PerturbationStudy | not reported | [respective notes §compute] |

Two consequences. First, the price of seeds: a paired four-seed design multiplies quantization and evaluation cost by eight relative to one unpaired run, and FragCal's quantization times per 7B model at W2 range from under a minute (RTN) to 6-24 h (AQLM) [FragCal, App. F.4]. The methods that most need variance estimates, the slow iterative ones at 2 bits, are the ones for which seeds are most expensive. Second, compute limits shape designs in ways that weaken the statistics: TaskStratifiedScaling reduces its Llama-3 grid to one factor at a time [TaskStratifiedScaling, App. D.1 p.14], PerturbationStudy limits its probe to four models [PerturbationStudy, p.4], and CalibrationOutliers truncates each language to 32 × 2048 tokens [CalibrationOutliers, Sec. 3.3 p.4].

The survey proposes that preparation time, peak memory, calibration-data size and hardware be reported separately, and reports none of them for any method [QuantizationSurvey, Sec. 6.3 p.56, note §compute].

---

## 8. Hidden assumptions and implementation tricks

**Nominal bits are not effective bits.**
- A GGUF level name such as q3_K_M names a tensor-type mix, not a bit width. For a 0.5B model whose 896-wide rows cannot hold 256-weight blocks, 96 to 144 of 169 matrices fall back to 4-bit types, and its "q2_K" and "q3_K" files run at 5.4 to 5.9 bpw [BrokenOnArrival, pp.2, 6].
- Moving 32 `attn_qkv` tensors from Q2_K to Q3_K (2.96 to 3.16 bpw) lifts an uncalibrated build from 0 to 21 of 164 [BrokenOnArrival, p.5].
- The translation study compares GGUF Q2_K with AutoRound 2-bit at group 32 and reports no bits per weight; the note flags, [FROM MEMORY], that K-quant recipes are mixed precision above their nominal width [TranslationEvaluation, note §2/3/4-bit].
- AutoRound group size differs by bit-width in that study (32 at 2-bit, 128 at 4-bit) [TranslationEvaluation, p.4].
- Scaling laws use nominal $B$ while sweeping group size from 32 to 1024 [TaskStratifiedScaling, note §hidden assumptions].
- The survey places SpQR entries of 4.63-4.71 and 3.89-3.96 bits in its "4-bit" and "3-bit" blocks [QuantizationSurvey, Table 3 note].
- The large-scale evaluation uses group 128 (or 64/80/96) without counting metadata [EvaluatingQuantizedLLMs, p.14].

**Effective calibration size is not the requested size.** A "Pile-128" control yields 110 to 121 valid sequences after filtering; AWQ controls have 90-104 blocks in 19 runs and 200 in five, against 208 for every treatment run; character targets do not guarantee a 2048-token sequence [FragCal, App. A p.15, pp.19, 21]. Sequence length differs by method inside one paper (512 for AWQ and OmniQuant, 2048 for GPTQ and SR-V2) [FragCal, App. F.2 p.22]. The translation study uses 20k samples in its main tables and 10k tokens in its calibration-language study [TranslationEvaluation, pp.4-5]. Several method papers never state calibration set, count or length at all [MagR, note §calibration; AWQ, Sec. 5.1 and note; EvaluatingQuantizedLLMs, note §calibration; BF16Tradeoffs, note §calibration]. The AWQ note flags its recollection of the code default (128 × 512) as [FROM MEMORY].

**Normalisation hides scale.** CalibrationOutliers normalises to the RedPajama-calibrated result, so a model whose 4-bit result is already poor reads as 1.0 [CalibrationOutliers, note §hidden assumptions]. Leaderboard V2 subtracts the random baseline [BF16Tradeoffs, p.5]. TaskStratifiedScaling adjusts by chance level and then drops points at or below 0.01 [TaskStratifiedScaling, Eq. 2 p.5, App. A.4].

**Scoring conventions differ.** Length-normalised accuracy for some tasks and plain accuracy for others [FragCal, p.23; ResQ, p.14]. Leaderboard V1 as run by BF16Tradeoffs uses generation-style MMLU and ARC-C and chain-of-thought GSM8k, so its scores are not comparable with log-likelihood numbers [BF16Tradeoffs, p.4]. HellaSwag scoring differences account for part of a 68.59 vs 64.66 full-precision gap between a reproduction and a published table [FragCal, Table 51 p.37]. BOS handling is set explicitly in some pipelines [FragCal, p.23; IntactKV, App. F p.14]. Harness versions in the notes include lm-eval 0.4.2, 0.4.3, 0.4.5, 0.4.9 and 0.4.11 [PrefixQuant, p.11; GuidedQuant, Table 12; ResQ, p.14; TaskStratifiedScaling, App. A.1; FragCal, p.22].

**Tooling faults masquerade as model faults.** Parallel scoring timed out and had to be redone serially; a file-order hash reported every rebuild as distinct; a missing pre-tokenizer type left an fp16 model at 16 of 164; a fallback chat template took two files from 13-15 of 15 to 5-6 of 15 [BrokenOnArrival, pp.3, 4, 7]. FragCal offloaded GPTQ's Cholesky to CPU because of NaN failures on its accelerator [FragCal, p.22].

**What is quantized.** Embeddings, LM head and KV cache are often left alone [BF16Tradeoffs, p.4]; comparison rows mix 16-bit and quantized embeddings [QServeCheck, note §hidden assumptions; the QServeCheck file is the LLM-FP4 paper, not QServe].

**Post hoc rules.** The rescue clause and the perplexity threshold in BrokenOnArrival were chosen after seeing the data, as the paper states [BrokenOnArrival, pp.3, 7, 9]. FragCal's recipe was selected on one seed and on five of the six models later used for evaluation [FragCal, note §hidden assumptions].

**Collated tables.** The survey's Tables 3-4 are collected from original papers or later studies with no calibration set, sample count or sequence length stated for any row, and its two tables give different full-precision baselines for the same models (Llama-2-70B 3.32 vs 3.31; Llama-3-70B 2.9 vs 2.86) [QuantizationSurvey, p.49, Tables 3-4].

---

## 9. Competing explanations and contradictory evidence

**(a) Is calibration insensitivity a property of modern models or of 4 bits?** CalibrationOutliers argues models: activation distributions narrowed from OPT to Llama-3 and Mistral [CalibrationOutliers, Sec. 4.5]. The alternative is that W4 GPTQ/AWQ is close to lossless, so any $H$ is good enough. FragCal's width sweep supports the second reading for the models it covers: the same models that show nothing at W4 show +1.8 pp at W2 [FragCal, Table 4 p.6]. CalibrationOutliers itself expects sensitivity to return at lower bits and does not test it [CalibrationOutliers, pp.5-6]. Both can be true. The notes contain no experiment that crosses model generation with bit-width.

**(b) Williams and Aletras versus CalibrationOutliers.** The latter says the former's variation falls within two standard deviations and questions its significance [CalibrationOutliers, p.8]. The same standard applies in reverse: "within two standard errors" on small downstream sets is not evidence of no effect. Neither underlying paper's numbers are in our notes beyond these statements.

**(c) Do single-pass methods respond to calibration composition?** FragCal's small-model panel says no at W3 (GPTQ +0.23 pp, CI [−0.91, +1.37]; AWQ −0.04). Its own 70B run says yes at W2 for GPTQ (+2.33 pp) once GPTQ is functional there [FragCal, Table 3, Table 5 p.6]. The matched-width class contrast at W3 is null (+0.06 pp, $p=0.875$) while a pairwise gap-closure test favours SR-V2 over AWQ ($p=0.010$) under method-specific controls [FragCal, App. B pp.17-18]. The paper flags both. The competing explanation for the headline pattern is headroom near the collapse boundary, not optimiser class *(the note raises this as an open question)*.

**(d) Language-matched calibration.** The translation paper claims a gain at 2 bits. Its text reports a +0.8 gain for Bengali calibration into English where its Table 8 shows −0.8 (71.5 vs 72.3), and claims 4-bit differences within 0.2 where the table shows 1.9 (63.9 vs 65.8). The single clean cell is En-bn +3.1, one run, 10k calibration tokens. Changing the English calibration corpus and size moves Bengali cells by 0.5 to 4.1, as much as the language effect [TranslationEvaluation, Tables 7-8, note §calibration-sensitivity]. ZipCal reports that target-language calibration is neither necessary nor sufficient, with a data-integrity caveat in its own note [ZipCal, Tables A5-A8]. CalibrationOutliers finds no language effect at W4 but evaluates only in English [CalibrationOutliers, Sec. 4.3].

**(e) Does quantization interact with decoding temperature?** The translation text says no. Its Table 5 gives a T = 0 to 0.8 drop of 2.1 / 0.8 / 2.2 for Q2_K against 1.3 / 0.5 / 1.5 for the original, mild evidence for an interaction [TranslationEvaluation, Table 5 p.8, note].

**(f) Is reasoning more fragile than recall?** TaskStratifiedScaling: yes on Qwen3 ($\beta$ of −1.356 for reasoning against −0.964 for memorisation); on Llama-3 the gap nearly closes (−1.645 vs −1.596) and CIs overlap [TaskStratifiedScaling, Tables 2, 3, 8]. The task taxonomy is by benchmark assignment and its sensitivity is untested. BF16Tradeoffs finds reasoning distills recover 97 to 100% at W4A16 except the 1.5B model, with AIME standard deviations larger than most gaps [BF16Tradeoffs, Table 4 p.7].

**(g) Outliers as a scale effect or a training artefact.** LLM.int8() framed outliers as emergent with scale; CalibrationOutliers reproduces naive W8A8 degradation only for OPT-6.7B and not for a 35B model [CalibrationOutliers, Sec. 4.4, p.8]. The large-scale evaluation finds OPT above 6.7B cannot take W4A8 and OPT-66B fails at W8A8 [EvaluatingQuantizedLLMs, pp.17, 19], and PerturbationStudy shows OPT-13B and larger collapsing to perplexity in the thousands under uniform W8A8 with abs-max scales [PerturbationStudy, Table 1 p.6]. All three are consistent with "OPT is special". The evaluation lesson: a conclusion drawn on one family is a conclusion about that family.

**(h) Clipping.** PerturbationStudy concludes clipping should be avoided; calibration-based methods report gains from clip search. The note points out the clipping probe gives no credit for the smaller step that clipping buys, so it does not test the trade-off those methods exploit (the specific methods named are flagged [FROM MEMORY] in the note) [PerturbationStudy, note §contradictions].

---

## 10. Findings buried in appendices

- **The largest seed variance in ZeroQuant-V2 is in an appendix table and unmentioned in the text** (1.277 PPL, W4A8, OPT-30b) [ZeroQuant-V2-verified, Table B.1 p.15].
- **SpQR's only seed evidence** is Appendix H, one model, and its main tables are single-seed [SpQR, App. H p.22].
- **Calibration-size exponents are not significant.** The confidence interval for the calibration exponent includes zero for the general, application and reasoning fits in both model families; only memorisation excludes it, barely on Qwen3 (upper bound −0.002) [TaskStratifiedScaling, Tables 7-8 p.15].
- **Extrapolation is worst where the prose is silent.** Qwen3-32B validation MAE is 0.0946 for memorisation, over four times in-sample; the prose highlights the other two tiers. The "validation" on Llama-3 is a refit, not a transfer of coefficients [TaskStratifiedScaling, Table 6 p.14, App. D.1].
- **Static activation scales are the dominant W4A8 failure**, and the fix is confined to down-projection inputs [EvaluatingQuantizedLLMs, Table 12 p.22].
- **AWQ hurts at W4 on LongEval for Vicuna** [EvaluatingQuantizedLLMs, p.45].
- **Table/figure inconsistencies that affect reading**: 70B Arena-Hard cells probably swapped between two tables; 70B V1 average 84.20 in one table and 84.40 in another [BF16Tradeoffs, Tables 1-3, 7, 12]. Figure cross-references and one caption in CalibrationOutliers point at the wrong method [CalibrationOutliers, note §inconsistencies].
- **Volume control.** Pile-128 to Pile-200 moves the five-model mean by −0.05 / +0.02 / +0.02 pp at W2/W3/W4, with a per-model range of −0.52 to +0.54 at W2; the paper says this cannot eliminate the volume confound [FragCal, Table 41 p.32].
- **Negative transfer.** OmniQuant on Gemma-2-9B loses 5.62 pp with the calibration recipe that helps elsewhere [FragCal, App. F.5 p.24].
- **Random QA does nearly as well as the engineered recipe** (+1.46 vs +1.93) and beats it on two models [FragCal, Table 57 p.43].
- **Iteration count as a hidden variable.** The calibration response changes sign with optimisation steps on some models (Mistral −3.5 at 10 iterations, +3.0 at 200), in tables the paper labels historical [FragCal, Table 37].
- **Code release.** Construction script only; the quantization and evaluation stack is not released [FragCal, checklist p.45].
- **Unreported run-to-run nondeterminism.** Results are not bit-exact across library versions or GPU kernels, per the translation paper's own statement [TranslationEvaluation, p.7].
- **Mixed-domain calibration hurts GPTQ perplexity while helping accuracy**, visible only in an appendix table [ZipCal, Table A3 p.20].
- **A headline average driven by one cell.** ZipCal's multi-domain mean exceeds the dense model because of a single MMLU-K value 14 points above dense [ZipCal, Table 4 p.8, note].

---

## 11. Failed approaches and rejected submissions

**Source limits.** The two summary files cover OpenReview reviews, meta-reviews and decisions only. The papers and rebuttals were not read. Scores may be post-rebuttal. In batch 2, only the first few hundred characters of each review's weaknesses and of the meta-review were read. Nothing here judges whether reviewers were right [rejected_papers/00, header; rejected_papers/01, header].

What reviewers flagged that concerns evaluation:

| Theme | Cases (as summarised from reviews) | Source |
|---|---|---|
| Broken or weak baselines | GPTQ row worse than RTN (LLM-QAT); GPTQ 3-bit at about 0% on math (PTQTP); a suspiciously large LLaMA3-70B QuaRot gain that made a reviewer question the baseline (Null Space) | [rejected_papers/00, items 3, 4, 6] |
| Perplexity-only evaluation | QuantEase; CVXQ ("perplexity-centric") | [rejected_papers/01, rows 3, 5] |
| Unequal granularity | QuantEase used per-channel while GPTQ/AWQ baselines normally use group 128; NashQuant "unfair granularity"; EfficientQAT weight-only vs W+A baselines called unfair | [rejected_papers/01, rows 3, 9, 11] |
| Bit accounting | PTQTP's "1.58-bit" is two ternary planes plus FP16 row scales, roughly 2.5-3 bits | [rejected_papers/00, item 4] |
| Missing strongest baseline | QTIP (LiftUQ), rotation methods (OSAQ), SpinQuant (TesseraQ), other VQ methods (PVQ), AdaRound/FlexRound (SignRound, LLM-QAT) | [rejected_papers/01, rows 8, 10, 13, 16, 17; rejected_papers/00, item 6] |
| Narrow model coverage | mostly Pythia (AXE); only OPT and old LLaMA (Output Alignment); no LLaMA-2 (CDQuant); small models (DiscQuant) | [rejected_papers/00, items 1, 5; rejected_papers/01, rows 1, 2] |
| Single evaluation context length | PrefixQuant tested only at 2048 | [rejected_papers/01, row 15] |
| Marginal gains | Null Space 1-3 points; Output Alignment 0.78% average, 0.13 PPL; LRQ 65.93 vs 65.86; CDQuant marginal at W4A16 | [rejected_papers/00, items 3, 5; rejected_papers/01, rows 1, 6] |
| Unexplained collapse | LLaMA-2-13B/PTB PPL 3166 vs 197.70 for the comparison method | [rejected_papers/00, item 5] |
| Ablation contradicts motivation | LRQ's rank ablation shows rank barely matters | [rejected_papers/01, row 6] |
| Evaluation design measures the wrong thing | Regurgitation study tested only sequences every FP model already reproduced, and exact-match can miss partial leakage (meta-review only; review bodies came back empty) | [rejected_papers/00, item 8] |
| Efficiency claims without measurements | AXE, FPTQ, PTQTP, DLLMQuant; SliM-LLM quantized model slower than FP16 in its own table | [rejected_papers/00, pattern list; rejected_papers/01, row 14] |
| Conclusions tied to one quantizer | "From Comprehensive Study to Low-Rank Compensation" (NeurIPS 2023, scores 7, 5, 4, 6) | [rejected_papers/01, row 4] |

The last row's title matches the ZeroQuant-V2 note's title; I take it to be the same work *(my inference from the title; the summary file does not say so)*. If so, the reviewer objection lines up with this chapter's reading that its sensitivity classes are perplexity-based and method-specific.

Three observations.

1. **Reviewers caught baseline failures that the papers' own text did not comment on.** The LLM-QAT GPTQ-below-RTN row is independently recorded in our reading note of the published version [LLM-QAT-verified, note; rejected_papers/00, item 6]. A below-RTN baseline is a reliable trigger for scrutiny (Section 6.3).
2. **Reviewers did not, in these summaries, ask for seeds.** No summarised review lists missing variance or missing significance tests as a main reason. The absence may be an artefact of truncation in batch 2. With that caveat, the review process enforces baseline coverage and bit accounting more than statistical resolution, which is consistent with how few accepted papers report variance (Section 1).
3. **A reject is a weak signal about a method.** Several of these became standard references; the venue list in batch 2 is from memory and marked for verification there [rejected_papers/01, "What stands out"; flagged from memory in the source]. The useful content of the reviews for this chapter is the list of evaluation failures, not the decisions.

One finding from a withdrawn paper matters independently of its method: lower layer-wise error does not imply lower block-wise error, according to the reviews' description of its analysis [rejected_papers/00, item 5]. This agrees with FragCal's decoupling of local loss and accuracy (Section 6.2), but the paper itself was not read.

A queued thread, "When Does the Calibration Source Matter for Low-Bit GPTQ" (ICLR 2027, withdrawn), is listed as found but not read [rejected_papers/01, Queue]. Nothing can be said about it.

**Failed evaluation ideas in the accepted literature.** Output heuristics (repetition, truncation) as a functionality test miss fluent failures [BrokenOnArrival, RQ3 p.7]. Per-model sensitivity classes by absolute PPL fail to flag a seed SD larger than the class width [ZeroQuant-V2-verified, Table B.1]. A pooled separable scaling law fails in the low-bit regime it is meant to describe [TaskStratifiedScaling, note §hidden assumptions]. Gap closure fails at W4 [FragCal, p.15]. Choosing referees by distributor led BrokenOnArrival's own v1 to a diagnosis that v3 retracts [BrokenOnArrival, pp.1, 7].

---

## 12. Open problems

1. **A variance budget for the standard benchmark.** No note contains a systematic measurement of seed SD for WikiText-2 perplexity across bit-widths, model sizes and method classes on current models. The available points (Section 6.1) come from OPT, LLaMA-65B and LLaMA-2 7B. Until this exists, the significance of a 0.03 PPL gain at 3 bits is unknown.
2. **Model generation crossed with bit-width.** Whether calibration insensitivity belongs to modern models or to 4 bits (Section 9a) needs OPT-era and current models at 2, 3 and 4 bits under one protocol.
3. **A margin-based account of accuracy change.** Section 2.3 predicts accuracy change from the margin density and the perturbation scale. Only two tables in the notes report anything like margins [EvaluatingQuantizedLLMs, Tables 8-9]. Reporting flip counts in both directions would cost nothing.
4. **Which perturbations persist?** The survey poses it directly: which perturbations are corrected by later computation and which redirect generation, and hence when local reconstruction objectives are sufficient [QuantizationSurvey, Sec. 8.1 p.61]. The matched-norm probe of PerturbationStudy is a tool for this but has only been applied globally.
5. **Token-matched calibration comparisons.** The survey proposes fixed-token-budget comparisons that vary domain mix, sequence length and statistical diversity, with repeated draws [QuantizationSurvey, Sec. 8.4 pp.63-64]. FragCal shows how hard matching effective counts is in practice [FragCal, App. A].
6. **Equal-bits comparisons across toolchains.** No study in the notes compares GGUF mixes, group-wise uniform, and vector quantizers at measured bits per weight on generation tasks.
7. **Unexplained non-monotonicities.** Calibrated Q3_K worse than calibrated Q2_K; the same recipe working at 1.5B and failing at 3B; 4-bit worse than 2-bit on Bengali source [BrokenOnArrival, pp.5-6, Table VI; TranslationEvaluation, note]. Each is a single-family observation with no mechanism.
8. **A perplexity pre-check with a known false-positive rate.** The 10-25x ratio is untuned [BrokenOnArrival, p.7].
9. **Why AWQ falls below RTN at W2 on a 70B model and at W4 on long context** [EvaluatingQuantizedLLMs, Table 5, p.45].
10. **Long-horizon evaluation.** Effects beyond two dialogue turns, whether weight and KV errors compound at long context, and whether quantized reasoning models emit more tokens at equal accuracy are open [EvaluatingQuantizedLLMs, p.9, note §open; QuantizationSurvey, p.60].

**What the notes are too thin to support.** I could not write a quantitative section on harness-version drift (versions are recorded, their effect is not measured in any note), on few-shot sampling variance, or on tokenizer/BOS effects on perplexity beyond the single pre-tokenizer case. The "flips" literature and KL-based distance metrics are not in the notes except through BF16Tradeoffs' text-similarity scores (70B/405B ROUGE-1 0.7, BERTScore 0.93; 8B ROUGE-1 0.62) [BF16Tradeoffs, Sec. 4.4 p.6], whose bar-to-format mapping the note could not recover. The Williams and Aletras study is known here only through what other papers say about it.

---

## 13. Sources

Read coverage is as stated in each note. All notes were written from extracted text; figures were read as captions only unless stated.

**Primary notes for this chapter (read in full for this draft)**

| Note | Paper | Read coverage stated in the note |
|---|---|---|
| EvaluatingQuantizedLLMs | Evaluating Quantized Large Language Models (ICML 2024) | All 45 pages incl. Appendices A-F; figure curve values not recoverable; Fig. 13 and Fig. 24 cell mappings approximate; Eq. 2 exponent ambiguous |
| BF16Tradeoffs | "Give Me BF16 or Give Me Death"? | All 14 pages; figure content not readable; Tables 5-6 have merged cells to be checked; several internal inconsistencies flagged |
| TranslationEvaluation | The Uneven Impact of PTQ in Machine Translation | All 11 pages; tables read from text, not rendered PDF; bits-per-weight caveat is [FROM MEMORY] |
| BrokenOnArrival | Broken on Arrival | All 11 pages; no appendices; Fig. 2 cells unassignable; Fig. 3 mapping of 13/25 inferred; imatrix formula is [FROM MEMORY] |
| PerturbationStudy | What Makes Quantization for LLMs Hard? | All 8 pages; no appendix; Figures 1, 3, 4, 5 not read numerically; Table 1 has cells flagged for checking |
| QuantizationSurvey | A Survey of LLM Quantization | Main text pp.1-64 in full; references pp.64-81 skimmed only; no appendix; Tables 1, 3, 4 column alignment to be re-verified |
| TaskStratifiedScaling | Task-Stratified Knowledge Scaling Laws | All 18 pages; figures read as captions only |
| CalibrationOutliers | Outliers and Calibration Sets have Diminishing Effect | All 21 pages in text; **no tables, no numeric values available**; Appendices D-E are figure-only |
| FragCal | When Calibration Data Matter in Sub-4-Bit LM Quantization | All 47 pages; Figures 1-5 as text only; Figure 1 and 2 label pairings unconfirmed |
| rejected_papers/00-quick-review-summaries | 8 OpenReview threads | Reviews, meta-reviews and decisions only; papers and rebuttals not read; one entry rests on the meta-review alone |
| rejected_papers/01-quick-review-summaries-batch2 | 17 OpenReview threads | Ratings, first ~450 characters of weaknesses, first ~650 of meta-review, decision; papers and rebuttals not read; later-publication venues from memory |

**Secondary notes (relevant sections read; the rest skimmed by keyword search)**

| Note | Used for | Read coverage stated in the note |
|---|---|---|
| ZeroQuant-V2-verified | sensitivity classes, seed table, C4 overlap | All 24 pages from page-marked text; PDF itself not opened |
| GPTQ | perplexity protocol; absence of variance | All 16 pages; figures as captions |
| GPTQv2 (GPTAQ) | calibration source differing between tables | 17 pages, all read |
| AWQ | Figure 8 calibration mismatch; missing calibration settings | pp.1-11 in full, references skimmed; code default flagged [FROM MEMORY] |
| OmniQuant | Tables A10, A11, A25 | All 25 pages |
| SpinQuant | Tables 4, 11, 13 | All 24 pages |
| QuaRot | calibration = evaluation corpus; unreported sign-vector variance | All 21 pages |
| SpQR | Appendix H seeds | All 26 pages |
| OWQ | seed spreads; OPTQ below RTN; PTB instability | All 13 pages |
| AQLM | Table 8; inconsistent repeated numbers | pp.1-20 in full |
| ZipCal | seeded SDs; perplexity vs accuracy under multi-domain calibration | All 24 pages; note carries a data-integrity caveat for multilingual tables |
| VPTQ | context lengths; C4 calibration | All 16 pages |
| MagR | unstated calibration; small margins | All 16 pages |
| GuidedQuant | task standard errors; baseline calibration budgets | All 27 pages |
| ScaleSensitivity | warning on tenths of a point; seed usage | All 56 pages; most figure values unreadable |
| FirstOrderError | three-seed averages without spread; GPTQ-below-RTN baseline | All 9 pages |
| LLM-QAT-verified | GPTQ below RTN | All 15 pages |
| AMQ | broken GPTQ rows; WikiText train/test overlap | All 19 pages |
| ResQ | WikiText overlap; SpinQuant reproduction | All 18 pages |
| PrefixQuant | baseline calibration set; harness version | All 23 pages |
| DuQuant | baseline reproduction differences | All 29 pages |
| IntactKV | judge nondeterminism | All 26 pages |
| KIVI | metric noise at 2 bits | All 15 pages |
| AdpQ | sub-point differences without seeds | All 13 pages |
| LLM-Mixed, QServeCheck | baselines copied under different settings | as stated in those notes; QServeCheck.pdf is the LLM-FP4 paper, not QServe |
| Atom-verified, BiLLM, SliMLLM, KVQuant, Q-Palette, SmoothRot | only the recorded absence of seeds or variance | as stated in those notes |

**Not used as sources.** Notes that record a wrong PDF were not cited for the intended paper: Atom.md, LLM-QAT.md, ZeroQuantV2.md, FPTQ.md (contains SignRound), SqueezeLLM.md (contains QLoRA), OutlierSuppressionPlus.md (contains SqueezeLLM). Where a verified or corrected note exists it was used instead.
