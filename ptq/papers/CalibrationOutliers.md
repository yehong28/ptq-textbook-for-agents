# Outliers and Calibration Sets have Diminishing Effect on Quantization of Modern LLMs

- **Title on page 1:** "Outliers and Calibration Sets have Diminishing Effect on Quantization of Modern LLMs" (matches the filename `CalibrationOutliers.pdf`).
- **Authors / affiliations (p.1):** Davide Paglieri (University College London, corresponding, d.paglieri@cs.ucl.ac.uk), Saurabh Dash (Cohere), Tim Rocktäschel (University College London), Jack Parker-Holder (University College London).
- **Venue / date / id (p.1):** "Preprint. Under review."; arXiv:2405.20835v3 [cs.LG], 5 Jun 2024.
- **Source read:** `ptq/inbox/text/CalibrationOutliers.txt` (page-marked text of `ptq/inbox/pdf/CalibrationOutliers.pdf`).

## Read coverage

- 21 PDF pages, all read in the text extraction: main text pp.1-9, references pp.10-12, Appendix A-C pp.13-15, Appendix D pp.15-18, Appendix E pp.19-21.
- **Important caveat: this paper has no tables. Every empirical result is a bar chart or heatmap.** The text extraction contains captions only, so no bar heights, perplexities, accuracies or error-bar sizes could be read. I did not view the figure images. All quantitative statements below are the paper's prose claims, not numbers.
- Appendix D (pp.15-18) and Appendix E (pp.19-21) are figure-only pages with no captions in the extracted text (only the page numbers survive); their content is known only from the main-text description on pp.6-7.

## Core problem

One-shot PTQ methods (GPTQ, AWQ, SmoothQuant) use a calibration set to estimate activation statistics and locate outlier features. Most of the folklore about outliers and calibration sensitivity was established on OPT. The paper asks whether that folklore still holds for newer models, through three controlled questions (Sec. 3, p.3):

1. Does calibration-set *quality* matter (real text vs. nonsense)?
2. Does a *content-specific* calibration set (the downstream task's own test data) help that task?
3. Does the calibration *language* matter for English evaluation?

Plus a replication of the LLM.int8() naive W8A8 degradation experiment (Sec. 4.4, p.6) and an activation/outlier analysis of the unquantized models (Sec. 4.5, pp.6-7).

Stated contributions (p.2): modern LLMs are notably less affected by quality, content and language of the calibration set than OPT 6.7B; modern LLMs are less affected by outliers; activation-distribution analysis explains this; the field should re-check its foundations on newer models.

## Mathematics

**The paper contains no equations, no derivations and no new method.** It is a purely empirical study. The only formal content is definitional prose (Sec. 2, pp.2-3):

- Weight-only quantization (e.g. W4A16): weights quantized, dequantized at inference, matmul in 16-bit float.
- Weight-and-activation quantization (e.g. W8A8): both quantized, matmul in low precision, no dequantization step.
- Naive W8A8 (Sec. 4.4, p.6): "per-channel weight quantization and per-token activation quantization with absmax".

For the chapter, the absmax scheme the paper names would be written as follows. This formula is **[FROM MEMORY]**, it is not printed in the PDF:

$$
s = \frac{2^{b-1}-1}{\max_i |x_i|}, \qquad \hat{x} = \frac{1}{s}\,\mathrm{round}(s\,x)
$$

with the max taken per output channel for weights and per token for activations. The mechanism the paper invokes in prose (p.3) is that a single extreme outlier inflates $\max_i|x_i|$, shrinks $s$, and so wastes most of the integer range on the remaining values.

## Algorithm / protocol (pseudocode reconstructed from Secs. 3-4, pp.3-7)

```
models  = {OPT 6.7B, Llama-1 7B, Llama-2 7B, Llama-3 8B, Mistral 7B, Command-R 35B}
methods = {GPTQ W4A16 (group size 128), AWQ W4A16 (group size 128), SmoothQuant W8A8}
calib_sets:
    quality   = {RedPajama, random ASCII punctuation + whitespace}
    content   = {RedPajama, ARC-Challenge (full test data), PiQA (full test data)}
    language  = FLORES+ per language, first 32 sequences of 2048 tokens

for model in models:
    for method in methods:
        for C in calib_sets:
            Q = quantize(model, method, calibration=C)
            ppl = perplexity(Q, WikiText2)
            acc = zero_shot_accuracy(Q, {ARC-Challenge, PiQA, WinoGrande})
            report normalized to RedPajama result (quality, content)
                   or to FP16 result (language)

# zero-shot baseline, no calibration
for model in models:
    Q = naive_W8A8(model)   # per-channel weights, per-token activations, absmax
    report WikiText2 ppl and avg accuracy normalized to FP16

# activation analysis on unquantized models
for model in models:
    for text in {RedPajama, nonsense, ARC-C, PiQA, each FLORES+ language}:   # 2048-token sequences
        collect activations of attention output-projection layers and the final FC layer, all layers
        (a) histogram in a small range around 0
        (b) average over sequences; keep top and bottom 1% of values;
            min/max-pool along hidden dim with kernel 32 (64 for Command-R 35B); plot
```

## Empirical findings, with references

No numeric values are available (see coverage caveat). Claims as stated in prose:

| Claim | Where |
|---|---|
| OPT 6.7B has markedly worse WikiText2 perplexity and lower average ARC-C/PIQA accuracy with the nonsensical calibration set than with RedPajama under GPTQ 4-bit; the other models are "not impacted". | Sec. 4.1, p.4; Figure 1 and Figure 2 (p.4); duplicated as Figure 14 and Figure 15 (App. B, p.13) |
| Same quality comparison under AWQ W4A16. | Figure 16, Figure 17 (App. B, p.13) |
| Same quality comparison under SmoothQuant W8A8: all calibration sets within standard error, OPT included. | Figure 18 (p.14) and prose App. B, p.13 |
| **Finding 1:** calibration-set quality does not significantly affect modern LLMs. | p.5 |
| Content-specific calibration (ARC-C, PiQA, both including the test questions and answers) gives no statistically significant gain over RedPajama for any model; results within two standard errors; ARC-C means fluctuate more than PIQA. | Sec. 4.2, p.5; Figure 3, Figure 4 (p.5); App. C Figures 20-25 (pp.14-15) for GPTQ, AWQ, SmoothQuant |
| **Finding 2:** content-specific sets show no statistically significant improvement. | p.5 |
| Language of calibration set: OPT 6.7B shows "severe performance degradation on most non-Latin-alphabet languages" with both GPTQ and AWQ; modern models are resilient. | Sec. 4.3, p.5; Figure 5 (GPTQ, p.5), Figure 6 (AWQ, p.6) |
| With SmoothQuant W8A8 all languages are within standard error, including OPT. | Sec. 4.3, pp.5-6; Figure 7 (p.6) |
| **Finding 3:** non-English calibration languages do not affect modern LLMs. | p.6 |
| Naive zero-shot W8A8: OPT 6.7B is the only model degraded; Command-R 35B shows "close to no performance degradation". | Sec. 4.4, p.6; Figure 8, Figure 9 (p.7) |
| Activation histograms: Mistral 7B is consistently narrowest; Command-R 35B has a wider base distribution; Meta models narrow progressively OPT -> Llama-1 -> Llama-2 -> Llama-3; non-English text widens distributions, most for OPT 6.7B and Llama-1 7B. | Sec. 4.5, pp.6-7; Figure 10 (p.7, English vs Mandarin Chinese); App. E (pp.19-21) |
| Outlier patterns: all models share a core pattern of one or two primary outlier dimensions, a few minor ones, and higher activations in first and last layers. OPT 6.7B has the highest outlier values and the most language-dependent patterns; Mistral 7B has the smallest maximum outliers. | Sec. 4.5, p.7; Figures 11-12 (p.8), Figure 13 (p.9); App. D (pp.15-18) |

## Calibration setup and calibration-sensitivity evidence

This paper is itself calibration-sensitivity evidence; it is the main "calibration barely matters for modern models at 4 bits" reference.

- **Default / gold-standard set:** RedPajama (described as an open replica of Llama's training corpus), Sec. 3.1, p.3.
- **Nonsense set:** uniform samples over ASCII punctuation and whitespace; sample printed in Appendix A, p.13.
- **Task sets:** ARC-Challenge and PiQA, including the full test data that is later evaluated (Sec. 3.2, p.4). This is deliberate test leakage, and it still does not help.
- **Language sets:** FLORES+, 2009 sentences in 205 languages across 30 alphabets; the tokenized corpus of each language is truncated to **the first 32 sequences of 2048 tokens** (Sec. 3.3, p.4).
- **Not stated in the PDF:** number of samples and sequence length for the RedPajama, nonsense, ARC-C and PiQA calibration sets in the quantization runs (only the activation analysis is said to use 2048-token sequences, p.6); random seeds or number of repeats; how the standard error bars are computed (presumably over evaluation examples, but the paper does not say).
- **No experiment varies the number of calibration samples or the sequence length.** Sensitivity is tested only along quality, content and language.

## Differences at 2, 3 and 4 bits

- **Only 4-bit weights (W4A16, GPTQ and AWQ, group size 128) and 8-bit (W8A8, SmoothQuant and naive) are tested. There are no 2-bit or 3-bit experiments.**
- The background mentions INT3 as a typical target and cites 4-bit as the "sweet spot" (p.2), nothing more.
- The one bit-width observation: sensitivity that is visible for OPT at W4 disappears at W8 (SmoothQuant), which the authors attribute to 8-bit weights not being "a particularly challenging quantization scheme"; they *expect* OPT to degrade again with lower-bit weight-and-activation quantization but do not test it (pp.5-6 and App. B, p.13).
- Implication for the chapter: the paper's robustness conclusion is established at 4 bits only. By the paper's own bit-width reasoning, calibration sensitivity should grow as bits drop, so its findings cannot be extended to 2-3 bits on the evidence given.

## Cross-layer / cross-block error and error propagation

- Nothing. The paper does not measure layer-wise error, error accumulation, or block interaction.
- The only layer-resolved content is the outlier heatmaps, where higher activation values in the first and last layers are reported for all models (p.7, Figures 11-13).

## Compute cost

- "most of our experiments were conducted on four L4 GPUs (24GB VRAM each)" (Sec. 6, p.9).
- Larger models were excluded for compute reasons (p.9); the FLORES+ truncation to 32 x 2048 tokens is justified by the cost of quantizing with many calibration sets (p.4).
- No runtimes, GPU-hours or memory figures are given.

## Hidden assumptions and implementation details

- Group size 128 for both GPTQ and AWQ (p.3). Other hyperparameters (GPTQ damping, block size, AWQ search grid, SmoothQuant alpha) are not reported.
- Normalization hides absolute scale: quality and content plots are normalized to the RedPajama result, language plots to FP16. A model whose 4-bit result is already poor would still read as 1.0 in the RedPajama-normalized plots.
- "No statistically significant difference" rests on overlapping standard-error bars or a two-standard-error band (p.5), not on a formal test, and the downstream sets are small enough that the bars may be wide. Absence of significance is not shown to be absence of effect.
- Evaluation is English-only (WikiText2 perplexity, ARC-C, PiQA, WinoGrande). Whether non-English calibration changes non-English quality is not tested.
- The activation analysis uses only attention output-projection layers and the last fully connected layer of each block (p.6), and visualizes averages over sequences, which would smooth out sporadic per-token outliers. The authors themselves concede newer models "are not entirely immune to sporadic outlier activations" (p.9).
- The bfloat16-vs-FP16 explanation for OPT's outliers is explicitly a hypothesis (p.8), supported by a GitHub issue citation (Metaseq, 2022), not by an experiment.
- Model age, architecture, tokenizer, training data and training precision are all confounded; OPT 6.7B is the single "old" model, so "old vs modern" is a one-vs-five comparison.

## Findings buried in appendices and internal inconsistencies

- App. B prose (p.13) repeats the claim that all calibration sets are within standard error under SmoothQuant W8A8 and the untested expectation that lower-bit W+A would hurt OPT.
- **Figure cross-reference errors:** Sec. 4.1 (p.4) cites "Figure 18" and "Figure 19" for the GPTQ quality results, while the GPTQ plots on that page are Figures 1 and 2. Figure 18 (p.14) is the SmoothQuant W8A8 perplexity plot.
- **Figure 19 caption (p.14)** reads "GPTQ 4-bit quantization" although it sits beside the SmoothQuant W8A8 perplexity plot, where a SmoothQuant accuracy plot would be expected. Either the caption or the figure is likely a copy-paste error; I could not check the image.
- Figures 14/15 (p.13) duplicate Figures 1/2, and Figures 20/21 (p.14) duplicate Figures 4/3 by caption.
- Appendix A's nonsense sample shows the set is punctuation and whitespace only, with no alphanumeric tokens.

## Contradictions with other work, as stated by the paper

- **Williams and Aletras (2023), arXiv:2311.09755:** they report that calibration data affects pruning and quantization and that Llama-1 7B downstream performance varies with the sampled set. This paper presents "a contrasting perspective" for newer models and argues their variations "mostly fall within two standard deviations of each other, questioning the statistical significance of their results" (p.8).
- **Dettmers et al. (2022), LLM.int8():** outliers were described as an emergent property at scale that breaks naive W8A8 above 6.7B. This paper reproduces the degradation only for OPT 6.7B and finds none for Command-R 35B, concluding outliers are a by-product of training, not of scale (p.6, p.8).
- **Agrees with Ahmadian et al. (2023), arXiv:2305.19268:** outliers are controllable through training choices (higher weight decay, lower dropout, gradient clipping, bfloat16) (p.8).
- Positions outlier-preserving methods (LLM.int8(), SpQR, SqueezeLLM) and difficulty-migration methods (SmoothQuant, AWQ) as increasingly unnecessary, arguing the emphasis should move to inference speed (abstract p.1, p.9).

## Limitations and open questions

Stated by the authors (Sec. 6, p.9): limited model range, no larger models, limited set of quantization methods; future work on low-precision weight-and-activation methods, especially on Mistral 7B, and RTN with the NF4 format.

Open questions for our chapter (my reading, not the paper's):

- Does the robustness survive at 3 and 2 bits, where calibration statistics carry more of the result? The paper gives no evidence either way.
- No calibration-size or sequence-length sweep, so it says nothing about sample-count sensitivity.
- Is the insensitivity a property of the models, or of 4-bit GPTQ/AWQ being close to lossless so that any calibration set is good enough? The normalization makes this hard to judge.
- Random punctuation working as calibration data for GPTQ implies the Hessian $H = 2XX^\top$ estimated from nonsense is close enough to the real one at 4 bits. That is a claim about activation second-moment structure that the paper does not test directly.
- No raw numbers are published in the PDF, so any quantitative use requires reading values off the bar charts.
