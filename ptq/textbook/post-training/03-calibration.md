# Calibration data

## Core

- [GPTQ (2022)](https://arxiv.org/abs/2210.17323v2) — Connected autoregressive model compression to a concrete sample statistic. The input Gram matrix determines the error metric and which weights can compensate for one another. Random text windows make that estimate tractable but leave its transfer to deployment unresolved. · [Repository walkthrough](../../repository-walkthroughs/core/2210.17323.md)

- [On the Impact of Calibration Data in Post-training Quantization and Pruning (2023)](https://arxiv.org/abs/2311.09755v2) — Established a controlled way to study corpus choice across models and repeated draws. Comparing disjoint samples separates corpus effects from sampling variability. A corpus label still bundles domain, tokenization and sequence composition.

- [Self-calibration for Language Model Quantization and Pruning (2024)](https://arxiv.org/abs/2410.17170v2) — Replaces inaccessible pretraining data with samples from the model being compressed. It establishes an external-data-free baseline for modern language models. The generation policy still decides which states enter the quantizer. · [Paper only](../../repository-walkthroughs/core/2410.17170.md)

## Methods

### Replace or regenerate the corpus

- [AdpQ (2024)](https://arxiv.org/abs/2405.13358v1) — Uses adaptive soft thresholding to separate salient weights without collecting activation samples. This removes the forward pass for selecting ranges but cannot directly observe a deployment-specific input direction.

- [FAQ (2026)](https://arxiv.org/abs/2601.11200v1) — Regenerates seed examples with a larger model in the target family. This supplies related text beyond the target’s own generation ability, while adding a second model and a potential mismatch in reasoning style.

- [ScaleQ-1.58 and AYOT (2026)](https://arxiv.org/abs/2608.01078v1) — Uses the original target’s solutions to domain problems during differentiable ternarization. The calibration loss now sees intermediate solution states. Its gains depend on the domain mixture, trace length and optimizer budget.

### Select by coverage or frequency

- [Preserving LLM Capabilities through Calibration Data Curation (2025)](https://arxiv.org/abs/2510.10618v1) — Combines source selection and sample processing with an activation-space selection stage. It addresses capability differences concealed by average language-model loss. A large candidate pool still requires profiling.

- [ZipCal (2026)](https://arxiv.org/abs/2603.16105v4) — Uses token frequency and lexical diversity to select examples without running a model-specific activation search. It lowers selection cost while leaving open whether distinct surface forms induce distinct internal computations.

- [CoverCal (2026)](https://arxiv.org/abs/2604.24008v1) — Formulates weighted coverage of rare activation channels as set cover. Redundant examples lose priority after their events are covered. Binary coverage leaves the magnitudes and joint occurrence of events underspecified.

- [MaCa (2026)](https://arxiv.org/abs/2602.07465v1) — Combines several context lengths and averages length-normalized per-sequence Gram matrices. Equal sequence influence changes the objective as well as the contexts. A deployment dominated by long requests may require different weights.

### Match an explicit use case

- [Calibrating Beyond English (2026)](https://arxiv.org/abs/2601.18306v1) — Tests multilingual calibration mixtures across languages and quantizers. The results challenge reliance on English text alone. Script, language, corpus and tokens per sentence can all change together.

- [Target-Aware Calibration Data Selection for Preserving Uncertainty (2026)](https://arxiv.org/abs/2608.21019v1) — Selects close decisions using the gap between the reference model’s leading option probabilities and adds anchor examples. It targets preservation of uncertainty, which can differ from maximizing the number of correct answers.

- [FragCal-DC (2026)](https://arxiv.org/abs/2611.11079v1) — Uses a low-bit scan to identify weak task families and supplements generic text with examples from their training distributions. This replaces a single general objective with a capability-retention criterion. Family selection can itself overfit.

- [Beyond 4 bits (2026)](https://arxiv.org/abs/2610.28537v2) — Studies how the data used for quantization interact with recovery training. A mixture that protects generation can cost question-answering quality. Recovery can also hide a poor choice of calibration examples.

### Sample the states visited by the model

- [DLLMQuant (2025)](https://arxiv.org/abs/2508.14090) — Varies diffusion step and mask pattern when collecting activations. Repeating the same text at several denoising stages changes what the quantizer observes even with fixed document coverage.

- [Quantizing Looped Transformers (2026)](https://arxiv.org/abs/2609.30820) — Examines what a first-pass input statistic misses when a shared block revisits its own outputs. Coverage across iterations is a separate choice from coverage across examples.

### Identify the limits of calibration

- [Outliers and Calibration Sets Have Diminishing Effect on Quantization of Modern LLMs (2024)](https://arxiv.org/abs/2405.20835v3) — Contrasts sensitivity in older and newer checkpoints. It challenges generalizing an outlier problem from a single architecture. Results for one bit width or quantizer do not establish robustness at lower precision.

- [Why Do Some Inputs Break Low-Bit LLM Quantization? (2025)](https://arxiv.org/abs/2506.12044v2) — Analyzes unusually fragile inputs and intervenes on components such as gates. This gives a way to locate a concentrated failure. Selecting examples after observing large errors complicates estimates of population risk.

- [The Calibration Forward Is Part of the Artifact (2026)](https://arxiv.org/abs/2612.26652v1) — Traces differences between repeated quantized builds to calibration execution, including attention backends. Fixed text and a seed can still produce different codes. The practical sensitivity must be checked for each runtime and model.

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#p3)

[DLLMQuant](../../../output/main-conference.html#paper-Q239) · [FAIR-Calib](../../../output/main-conference.html#paper-Q180)

### Manuscript studies

#### I.3.1 · DLLMQuant: A Post-Training Quantization Framework Tailored for Diffusion-Based Large Language Models

**ICML 2026 · #239** · Chen Xu, Zhixuan Chen, Dawei Yang

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xu26h/xu26h.pdf) · [Proceedings](https://proceedings.mlr.press/v306/xu26h.html) · [OpenReview](https://openreview.net/forum?id=fl93PQfTT6)

##### What the paper does  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xu26h/xu26h.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xu26h/xu26h.pdf#page=4) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xu26h/xu26h.pdf#page=7)

A diffusion language model revisits a partially masked sequence as it generates text. A token can attend to visible positions on either side, and the proportion of masked positions changes from step to step. DLLMQuant builds calibration batches that vary both the decoding step and the mask fraction. It uses prediction certainty in weight quantization and attention between positions in activation quantization.

The calibration sampler divides the decoding trajectory into blocks and maintains separate counts within each block. It sorts candidate states into four bins using boundaries of 0.2, 0.5 and 0.8 for the fraction of positions already visible. Its target proportions are 30%, 20%, 20% and 30%. Once a bin reaches its quota, further observations there are skipped.

##### How the authors studied it  ·  [pp. 1–2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xu26h/xu26h.pdf#page=1) · [pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xu26h/xu26h.pdf#page=4) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xu26h/xu26h.pdf#page=7)

The authors combine these changes with AWQ or QuaRot and evaluate multiple-choice questions, generated code and arithmetic on diffusion language models.

The authors use symmetric uniform levels per weight channel and asymmetric levels per activation token, without fine-tuning. The model set includes LLaDA-8B, LLaDA-1.5-8B and Dream-7B. The comparison on the original LLaDA pairs ARC-Challenge multiple-choice accuracy with performance on generated arithmetic answers in GSM8K at the same weight and activation widths.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xu26h/xu26h.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xu26h/xu26h.pdf#page=5) · [p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xu26h/xu26h.pdf#page=7)

LLaDA-8B W4A4 QuaRot nearly preserves ARC (44.20 versus 44.03 full precision) but GSM8K falls from 67.48 to 44.57. Adapting QuaRot with DLLMQuant++ recovers 56.25 on GSM8K (Table 1). The separate iterative error diagnostic shows much less accumulation at INT8.

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xu26h/xu26h.pdf#page=8)

> “On some tasks such as TruthfulQA-MC2 and Arc-Challeng, the results based on QuaRot are not far behind DLLMQuant.”

##### Our interpretation of the idea

A position that looks unimportant early in decoding can later supply evidence for several unresolved tokens. Errors may therefore recur through successive revisions of an answer. I would replay the same sequence of masks with and without feeding rounded predictions back into the next step. The difference would separate error accumulation from inaccurate estimates of each step’s activation range.

#### I.3.2 · FAIR-Calib: Frontier-Aware Instability-Reweighted Calibration for Post-Training Quantization of Diffusion Large Language Models

**ICML 2026 · #180** · Haoyu Huang, Linlin Yang, Sheng Xu, Boyu Liu, Guodong Guo, Zhongqian Fu, Hang Zhou, Baochang Zhang

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26br/huang26br.pdf) · [Proceedings](https://proceedings.mlr.press/v306/huang26br.html) · [OpenReview](https://openreview.net/forum?id=bIHzsBaiu8)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26br/huang26br.pdf#page=1) · [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26br/huang26br.pdf#page=4) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26br/huang26br.pdf#page=7)

A diffusion language model predicts many masked positions in parallel. In each round it commits to some predictions, which become context for later rounds. FAIR-Calib observes when a full-precision model makes these commitments and how reliable its predictions were while each position remained masked. It uses these measurements to weight the error in hidden states during layerwise calibration.

The authors add the two signals over the teacher’s diffusion trajectory, align the resulting weights to the calibration window and normalize them. They then reuse this fixed positional prior while passing fully observed tokens through the model. The optimization changes quantization parameters layer by layer, with the pretrained weights frozen and the teacher’s hidden states supplying reconstruction targets.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26br/huang26br.pdf#page=1) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26br/huang26br.pdf#page=7)

On Dream-Base the authors vary when to emphasize newly committed positions and separately vary the number of examples used to estimate the weighting prior.

The default prior uses 512 probing examples. The timing sweep changes the coefficient on the commitment event while keeping the masked-position term. Table 3 also evaluates each term alone. The shared evaluation suite ranges from PIQA, BoolQ and the ARC splits to MMLU, HumanEval and GSM8K.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26br/huang26br.pdf#page=1) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26br/huang26br.pdf#page=7) · [p. 16](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26br/huang26br.pdf#page=16) · [p. 19](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26br/huang26br.pdf#page=19)

On ten Dream-Base W4A4 tasks, late emphasis averaged 62.58%, uniform weighting 63.21%, removing the time term 62.89% and early emphasis 64.64%. The probing sweep gave 63.15%, 63.56%, 64.64% and 64.63% at 128, 256, 512 and 1,024 examples respectively (Table 4).

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26br/huang26br.pdf#page=8)

> “Early-boost performs best, consistent with the intuition that earlier commits influence more subsequent refinement steps and thus have higher downstream impact.”

##### Our interpretation of the idea

Late decisions are closest to the final output, which makes their errors easy to associate with a wrong answer. An early commitment can be more consequential because later rounds repeatedly use it as context. Measuring how many later predictions change after correcting one early token would test that mechanism beyond the single-model schedule comparison.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### The same calibration examples help two methods and hurt a third

[PPCC: Price-Preserving Calibration Coresets for Post-Training Quantization](https://openreview.net/pdf?id=dbB7Ni8kVL)

Suppose there is room for one more bit in either of two equally large layers. You could run both versions of the model over thousands of passages to see which layer benefits more. You could also run them on a few dozen passages and get exactly the same answer. Even a sample that makes both versions look much worse than they really are will do, provided it exaggerates their mistakes by roughly the same amount. The opportunity here is to throw away most of the calibration data while preserving the difference that decides where the bit goes.

The authors call the estimated damage from a choice of quantization settings its **price**. Think of this as a prediction of how much the model’s next-token probabilities will change. If two choices have similar prices, a small error in estimating their difference can reverse the decision. A passage that causes spectacular errors under both choices may tell us less about that difference than a mundane sentence on which only one choice struggles.

PPCC tries to find a small subset, called a coreset, that gets these comparisons right. One statistic it collects is the average squared activation of each input channel. The motivation is easy to see for a single weight. An error in that weight gets multiplied by the value entering the channel. Double that input and the squared output error from the weight grows fourfold. PPCC gives more importance to matching a channel’s average squared activation when the candidate configurations differ greatly in their sensitivity to that channel. It adds passages one at a time, accounting for how far an unusually large activation could take the sample past the target.

In the paper’s first experiment, the authors could actually check which choice the full dataset preferred. They priced 32 ways of assigning three bits to eight of Llama-3.2-1B’s sixteen blocks and four bits to the other eight. With just 32 passages, PPCC recovered the winner among those candidates on the full pool of 9,646 C4 passages. That makes a compelling case for using the subset when the allocator asks the very question the authors designed it to answer. A reviewer asked how much further that success would travel.

> “How does PPCC perform when combined with **other configuration selection methods**, such as AMQ and HIGGS?”
>
> [Reviewer vftk · Follow-up](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=7Kx4oKuSWX) · Question before the extra experiments

**Three ways to decide where a bit is worth spending**

The authors took the question to a larger model. In the main 8B setup a calibration sample consists of 32 passages of 2,048 tokens each. PricePTQ compares the prices that PPCC tries to preserve. AMQ measures how much a candidate changes the original model’s predicted probabilities using Jensen–Shannon divergence. HIGGS goes about the decision differently. It adds a little noise to each layer in turn and measures the resulting change in perplexity. The larger the increase for a given amount of noise, the stronger the case for spending bits on that layer.

**Primary benchmark** · Multitask accuracy · Recover the full dataset’s preferred allocation and keep accuracy high at the same bit budget. The score averages PIQA, WiC, ARC-Challenge and HellaSwag.

**Secondary checks** · WikiText-2 perplexity and agreement with the ranking obtained from the full calibration set.

**Model and memory** · Llama-3.1-8B Base. At 3.25 bits per weight, about 3.25 GB of codes replace a nominal 16 GB at 16 bits, before overhead. Each row changes random sampling to PPCC. GPTQ builds the final model.

| Allocation rule | Perplexity ↓ | Task average ↑ |
| --- | ---: | ---: |
| PricePTQ | 14.34 → 8.71 | 60.47 → 61.88 |
| AMQ | 12.20 → 11.26 | 61.22 → 61.62 |
| HIGGS | 18.94 → 15.82 | 59.83 → 52.10 |

With HIGGS, the four-task average **fell by 7.73 percentage points**. Evaluating the new checkpoint on WikiText-2 alone would have made the switch look successful. Perplexity rewards a model for assigning more probability to the words that occur in the text, averaged on a log scale over many tokens. On a multiple-choice task the decisive event can be a small change that puts a wrong answer just ahead of the right one. The table gives no breakdown of which decisions flipped, but it shows how much the choice of evaluation would have changed the recommendation.

**Why would adding noise appear to help a layer?**

The authors found a clue in the measurements HIGGS used to make its decisions. On the PPCC passages, they report that the change in perplexity was smaller than the measurement noise for most attention layers. Imagine trying to estimate a slope from two readings whose difference is smaller than the uncertainty in the readings. Even the sign can change. HIGGS returned negative sensitivity estimates for **89 of 224 layers**, making them look as if extra noise might help. On three random samples the count ranged from 0 to 23. The resulting PPCC allocation gave two bits to 96 layers, compared with 10 to 35 under random sampling.

There is a subtlety in assigning blame. The same passages served twice, first to allocate bits and then to help GPTQ choose the actual rounded weights. For AMQ the authors separated those roles. When they used the same data to round both allocations, the allocation selected with PPCC still led by 0.75 to 1.32 points. The corresponding HIGGS comparison would be especially revealing. If the loss persisted with the rounding data held fixed, one could then repeat the sensitivity measurements on fresh passages and check whether the layers assigned two bits still looked unusually tolerant of noise. That would test the authors’ explanation for the failure directly.

[ICLR 2027 · rejected submission](https://openreview.net/forum?id=dbB7Ni8kVL) · [Three allocation methods](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=BpqbVNSjCP) · [Benchmark definitions](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=2wYe1J68WL)

### Two corpora agree on the winner and arithmetic still reverses it

[GEMQ, ICML 2026, Table 3](https://proceedings.mlr.press/v306/deng26t.html) compares global and local allocation pipelines at two bits per expert weight on Mixtral-8×7B. After C4 calibration, GEMQ beats PMQ on C4 perplexity (10.89 versus 11.36) and WikiText-2 (6.03 versus 6.10). On GSM8K it loses 12.89% to 19.48%. Adding 128 MATH sequences to the 128 C4 sequences for calibration and fitting narrows the gap to 23.12% versus 23.84%.

**Missing control.** Compare the mixture against 256 C4 sequences. The added material changes both domain and sample count. Router fitting also differs between the two pipelines, so this comparison cannot isolate the allocation algorithm.

## Future work

### Can a calibration set preserve the ranking of quantizers?

GPTQ estimates a matrix that serves every candidate reconstruction. Many directions may be irrelevant to the few choices a deployment permits. Build a weighted subset that preserves differences in loss between candidate pairs, including nearly tied pairs. Compare its size with a spectral approximation to the whole Gram matrix at the same decision error. Hold out a grid family. Failure on that family would limit reuse to an explicitly enumerated menu.

### Which rare events must occur together?

CoverCal rewards seeing an extreme channel at least once. Two channels firing together can set a shared activation scale or change the sign of a cross term in the output error. Select windows to cover high-cost coactivations estimated on a small pilot, then compare with sets matched on every marginal exposure. Construct a negative control by shuffling the association between channels and groups. A persistent gain after shuffling would weaken the shared-range explanation.

### What would justify ending calibration early?

A stable average loss can coexist with unstable choices on a few influential layers. Combine MaCa’s length strata with sequential confidence intervals for differences between the leading candidates. Stop sampling when even reversing all unresolved choices has a small upper bound on additional loss. Repeatedly test calibration streams with bursts of long documents. Compare stopping cost and actual regret with a fixed token budget. Bounds that require independent tokens should fail this test.

### Can a smaller model select data for a larger relative?

FAQ exploits a larger model to regenerate data. Reverse the cost relationship by profiling a small relative and selecting examples for an expensive target. Align examples by predictions or subspace similarities without assuming shared hidden coordinates. Estimate transfer on a small target audit sample and fall back to ZipCal when agreement is poor. Count both profiling passes. An unrelated model with a shared tokenizer provides a control for how much the family relationship actually contributes.

### How should a multilingual selector count exposure?

Calibrating Beyond English leaves open whether balancing languages, characters, tokens or activation energy best protects a multilingual service. Use aligned translations and controlled transliterations to vary script and segmentation while holding meaning close. Fit a selector that balances residual-stream directions after discounting repeated subword fragments. Test both semantic tasks and exact names on unseen scripts. Improvements confined to length-normalized perplexity would suggest a scoring effect rather than broader language coverage.

### Can a client contribute useful statistics without exporting examples?

GPTQ uses input second moments, making it possible to pool summaries across devices. Evaluate clipped low-rank summaries with aggregate noise under an explicit document-level privacy budget. Derive how uncertainty in a small eigenvalue propagates into a damped compensation step. Compare with public self-calibration at equal model quality, communication volume and local compute. If preserving rare directions requires an unacceptable privacy budget, test contributing only rankings of a fixed public candidate set.

### How much text can a selector discard before it loses chronology?

MaCa varies window length. A harder question is which distant tokens are essential to reproduce the state at one chosen position. Fit on full contexts, isolated suffixes and suffixes preceded by cached prefix states. Match the scored positions exactly and measure changes in the resulting codes. Refresh a subset of prefix states after quantizing earlier layers. If a stale prefix is worse than a short clean suffix, the refresh schedule becomes part of the calibration problem.

### Can capability selection anticipate a task absent from the pilot?

FragCal-DC targets weaknesses detected by an initial low-bit scan. Learn a distribution over activation changes associated with lost capabilities across training families, then choose documents that bound the worst predicted loss over mixtures of these changes. Reserve entire model families and task formats. Compare with generic text, a uniform training mixture and an oracle with access to the missing family. A vanishing oracle gap would argue against building a more elaborate selector.

### How large is the corpus effect compared with variation between fits?

The Calibration Forward Is Part of the Artifact suggests a competing source of apparent dataset effects. Cross independently drawn document sets with repeated fits of the same quantizer, preserving the exact token order within each set. Replay identical layer inputs to localize the first grid change and quantify how often corpus rankings reverse. Test a design that spends a fraction of the sampling budget on repeat builds. If rankings hold despite many code changes, bitwise instability alone is a poor allocation signal.

### Should calibration minimize expected loss or insure against tail failures?

Why Do Some Inputs Break Low-Bit LLM Quantization? identifies fragile cases after compression. Fit a predictor of exceptional loss using only uncompressed features, then optimize a mixture of mean and upper-tail risk with a fixed allowance for rare examples. Compare with random oversampling and a selector using actual low-bit errors. Measure extreme failures on unseen corpora and the loss imposed on ordinary requests. A predictor that mainly selects longer documents should lose its advantage after length matching.

### How much of a trajectory must appear in the calibration set?

DLLMQuant and the looped-transformer study treat different paths through repeated computation. Fix the number of distinct input documents and the number of captured states. Compare uniform sampling over steps with sampling proportional to the change in the leading input subspace. Replay the resulting quantizer on trajectories generated by the compressed model. If the best teacher-state sample still misses important directions, ask whether a small fraction of on-policy states closes the gap.
