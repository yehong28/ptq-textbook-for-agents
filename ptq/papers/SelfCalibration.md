# Self-calibration for Language Model Quantization and Pruning

- **Title check (p.1)**: the title printed on page 1 is the heading above. It matches the paper named in the task (arXiv 2410.17170) and the filename.
- **PDF**: `ptq/inbox/pdf/SelfCalibration.pdf` (19 pages)
- **Authors (p.1)**: Miles Williams (1, 2), George Chrysostomou (2), Nikolaos Aletras (1)
- **Affiliations (p.1)**: 1 University of Sheffield; 2 Enterprise AI Services, AstraZeneca
- **Venue / status**: no venue is printed anywhere in the PDF. The layout is ACL style, with Limitations and Ethical Considerations sections and thanks to anonymous reviewers (p.9), so it reads as a peer-reviewed camera-ready. [FROM MEMORY] NAACL 2025.
- **arXiv stamp (p.1 margin)**: arXiv:2410.17170v2 [cs.CL], 26 Feb 2025
- **Code (p.1, footnote 1)**: https://github.com/mlsw/llm-compression-calibration
- **Funding (p.9)**: UKRI grant EP/S023062/1 (CDT in Speech and Language Technologies) for MW; EPSRC grant EP/Y009800/1 (RAI UK Keystone) for NA.
- **Relevance to a PTQ chapter**: this is a calibration-data study, not a quantizer. Quantization is off-the-shelf AWQ and GPTQ at one setting (4-bit weights, group size 128, activations untouched). Half the paper is pruning (SparseGPT, Wanda), which is where the method's larger gains are; the one clear quantization gain is GPTQ on Gemma 2B (+1.2 over C4). Its value here is multi-draw calibration-sensitivity evidence at W4 with a random-token floor and a self-generated source.

## Read coverage

- 19 pages. Read in full: pp.1-9 (Sections 1-7, Limitations, Ethical Considerations, Acknowledgments) and pp.15-19 (Appendices A-E, Tables 5-13). Skimmed: the references, pp.9-14.
- Read both ways: the page-marked text, and all seven rendered PDF chunks (pp.1-3, 4-6, 7-9, 10-12, 13-15, 16-18, 19), so every equation, table and figure was seen as typeset.
- How numbers were transcribed: Tables 2, 4, 8, 9-13 and the Figure 3 cells were machine-parsed from the PDF text layer, then checked. (a) Every row of Tables 2 and 9-13 was matched against a second, layout-mode extraction of the original PDF. (b) Every printed Mean in Tables 9-13 equals the average of its ten task columns to within 0.06. (c) All 100 cells of Table 2 and its five uncompressed values equal the Mean columns of Tables 9-13, standard deviations included. (d) Each Figure 3 panel's minimum and maximum equal its printed colour-bar endpoints, and its (1.0, 1.0) cell equals Table 2. Bold and highlight in Table 2 were read off the rendered page and agree with the caption's rule applied to the numbers.
- Not printed: Figure 2 prints no values (curves, shaded bands, axis ticks, legend). The first pass took from it only the two numbers that the prose states on p.7. The figure is a vector drawing, though, and in the verification pass the 40 mean curves and their std bands were read from its path coordinates (see Ablations). Those values are recovered, not printed. Figure 3 prints means only, no standard deviations. The page images of Tables 9-13 are small; their digits rest on the text layer and their layout on the image.
- Verification pass (independent reader): all 19 pages were read again from the page-marked text and from all seven rendered chunks. Every copied table and figure cell (1,585) was compared by script with the text layer, and the numeric tokens of every table and figure page were compared with a separate pypdf extraction of the original PDF. Bold and highlight in Table 2 were confirmed from the PDF itself: 11 cells are set in the bold face and 17 lie on a filled rectangle. Changes are listed in the Verification log at the end.
- Absent from the PDF: venue, runtimes, seeds, library versions, perplexity of any compressed model.
- No text addressed to an automated reader was found in the PDF.
- [FROM MEMORY] marks anything not in the PDF. Items labelled mine are my own derivations and arithmetic on the printed numbers.

## Core problem

PTQ and pruning methods (GPTQ, AWQ, SparseGPT, Wanda) need a small unlabeled calibration set to produce layer activations (p.1). The convention is randomly sampled web text such as C4, used as a stand-in for the training distribution (p.1, p.3). The abstract names two problems (p.1): unrepresentative calibration examples can hurt the compressed model, and training data is increasingly withheld, so representativeness cannot even be checked. Prior hints that calibration data matters are cited from Jaiswal et al. 2024, Williams and Aletras 2024, Zeng et al. 2024 and Kurz et al. 2024 (p.1). Table 1 (p.2) is the evidence for the availability problem:

| Model | Weights open | Training data open |
|---|---|---|
| GPT-4 | no | no |
| Mistral | yes | no |
| Llama 2 | yes | no |
| Falcon | yes | yes |
| Phi-2 | yes | no |
| Gemini | no | no |
| OLMo | yes | yes |
| Claude 3 | no | no |
| Gemma | yes | no |

The caption says the models were selected by benchmark performance and are ordered by publication date; no further selection rule is given. Two reasons are offered for withheld data: legal liability from data licensing, and privacy when proprietary or personal data are used (p.2).

Also on p.2: released data can disappear later; The Pile is no longer distributed for copyright reasons. That matters to this project because AWQ's default calibration source is the Pile (`AWQ.md`).

Claimed fix (Sec. 3, p.3): generate the calibration set from the model that is about to be compressed. Condition on the beginning-of-sequence token only, sample with a temperature (optionally scheduled), use no external text. Hypothesis (p.3): the model's learned distribution approximates its training distribution, so its own samples are more representative than a proxy corpus and should preserve downstream accuracy better. The paper adds that even when the exact training data is available, single examples can be noisy and deviate from the overall distribution (p.3), so the proposal is not limited to the closed-data case. Earlier data-free quantization in vision synthesised inputs by matching batch-norm statistics, which LLMs do not have (p.3). Novelty as claimed (p.3): synthetic calibration data for post-training LLM compression had not been systematically explored before. LLM-QAT, which trains a quantized model on self-generated text, is not cited (see Relation to other work).

What fails without the method: nothing dramatic. With C4 calibration, 4-bit GPTQ is already within 0.6 to 2.0 points of the uncompressed ten-task mean and AWQ within 1.2 (Table 2; my subtraction). The case for the method is independence from external corpora, plus a claimed accuracy edge. Against the other two synthetic sources the edge holds in all ten pruning cells and in seven of ten quantization cells. Against the better real source it is 5 wins and 5 losses for pruning and 3 wins, 3 ties and 4 losses for quantization, and the sign follows the model, not the method (see Results). The compressors themselves are unchanged; there is no new objective and no theorem.

## Mathematics

No numbered equations, no theorems, no derivations. Four display formulas, all definitional.

**Next-token distribution with temperature (unnumbered, Sec. 3.2, p.4).** Logits $u_{1:|\mathcal V|}$ are produced from the context $w_{1:i-1}$; $t_i$ is the temperature at step $i$:

$$P(w_i \mid w_{1:i-1}) = \frac{\exp(u_i/t_i)}{\sum_{j=1}^{|\mathcal V|}\exp(u_j/t_i)}$$

As printed, $i$ indexes both the sequence position (in $w_i$, $t_i$) and the vocabulary entry (in $u_i$). Unambiguous restatement (mine): $P(w_i = v \mid w_{1:i-1}) = \exp\!\big(u^{(i)}_v/t_i\big) \big/ \sum_{v'\in\mathcal V}\exp\!\big(u^{(i)}_{v'}/t_i\big)$.

**Linear temperature schedule (unnumbered, Sec. 3.2, p.4).** Over the first $n$ generation steps:

$$t_i = \begin{cases} t_{\text{initial}} + \dfrac{i}{n}\,\big(t_{\text{final}} - t_{\text{initial}}\big) & i \le n \\[4pt] t_{\text{final}} & i > n \end{cases}$$

Special cases named on p.7: $t_{\text{initial}} = t_{\text{final}} = 0$ is greedy decoding; both equal to 1 is standard (ancestral) sampling; $t_{\text{initial}} = t_{\text{final}}$ is constant-temperature sampling. Motivation, stated as a hypothesis (p.4): with no context, the first few tokens decide content and coherence, so a schedule lets the prefix be diverse and the continuation confident, or the reverse. The schedule idea is credited to Carlini et al. 2021 (p.4).

Steps the paper skips (all mine):

1. Tempering identity. If $p = \mathrm{softmax}(u)$ then $\mathrm{softmax}(u/t)_v = p_v^{1/t} \big/ \sum_{v'} p_{v'}^{1/t}$. So $t<1$ sharpens, $t>1$ flattens, $t \to 0^+$ gives $\arg\max$ and $t\to\infty$ gives the uniform distribution. Only $t = 1$ samples from the model's own distribution. Since the hypothesis is about that distribution, any other temperature tests something else.
2. Zero temperature. The formula is undefined at $t_i = 0$; the paper treats the all-zero case as greedy by convention (p.7). In mixed cells of Figure 3 with $t_{\text{final}} = 0$ and $t_{\text{initial}} > 0$, $t_i = t_{\text{initial}}(1 - i/n)$ reaches 0 at $i = n$. The left column of every Figure 3 panel is therefore a short sampled prefix (nine or ten tokens, depending on the indexing question in step 3) followed by greedy decoding for the rest of that generation.
3. Indexing. Counting $i$ from 1 gives $t_1 = t_{\text{initial}} + (t_{\text{final}} - t_{\text{initial}})/n$ and $t_n = t_{\text{final}}$, so $t_{\text{initial}}$ itself is never applied. Counting from 0 applies it to the first token. The prose says the schedule starts from $t_{\text{initial}}$ (p.4); the formula does not settle which is meant.
4. Determinism of greedy cells. With $t = 0$ throughout and a BOS-only context, generation as described is deterministic. If each example is generated from scratch, all 128 examples, every concatenated continuation, and all five nominally distinct sets would be the same token sequence, unless the first-token stop-word restriction (below) is sampled. The (0, 0) cells of Figure 3 would then measure calibration on one sequence repeated. The paper does not discuss this and I have not checked the code. Added in verification: the paper's own figures fit this reading only in part. One repeated sequence would give GPTQ and SparseGPT the Hessian of a single example, so the greedy cell should sit near the n = 1 points of Figure 2. It does for Gemma 2B (GPTQ 58.3 against 58.4, SparseGPT 42.5 against 41.6) and does not for SparseGPT on Phi-2 (52.1 against 45.1; see the bullet on the greedy cell under Sampling strategy). The Phi-2 greedy sets therefore seem to hold more than one distinct sequence, which would happen, for example, if examples were cut from one continuous stream of concatenated generations. The one-sequence reading is a possibility, not a finding.

**The hypothesis in formal terms (mine; the paper states it in words, p.3).** Maximum-likelihood training minimises $\mathrm{KL}(p_{\text{data}}\,\|\,p_\theta)$ up to a constant. A calibration statistic is an expectation, for example the layer-input second moment $H_\ell(q) = \mathbb E_{x\sim q}\big[X_\ell(x)X_\ell(x)^\top\big]$. For any feature map with $\|\phi(x)\| \le B$:

$$\big\|\mathbb E_{p_{\text{data}}}\phi - \mathbb E_{p_\theta}\phi\big\| \;\le\; B\,\|p_{\text{data}} - p_\theta\|_1 \;=\; 2B\,\mathrm{TV}(p_{\text{data}},p_\theta) \;\le\; B\sqrt{2\,\mathrm{KL}(p_{\text{data}}\,\|\,p_\theta)}$$

(triangle inequality, then Pinsker). So if the model fits its training distribution, statistics from $t=1$ samples approach those from training data. Two caveats. The KL is over whole 2,048-token sequences and grows roughly linearly with length, so the bound is vacuous at any realistic per-token gap. And nothing in the paper measures a divergence, $H_\ell$, or any activation statistic; the hypothesis is tested only through downstream accuracy. The paper calls $p_\theta$ a learned posterior (p.3); it is the model's predictive distribution, no Bayesian posterior is involved.

**Where the calibration set enters the compressors (not in this PDF; from the project notes).** GPTQ: through the layer Hessian $H = 2XX^\top$ plus damping, whose inverse drives every weight update (`GPTQ.md`, Eq. 1-2 of that paper). AWQ: through the per-input-channel mean magnitude $\mathbf s_X$, the scalar search over $\alpha$ in $\mathbf s = \mathbf s_X^{\alpha}$, and the clipping search, each scored by $\|Q(W\,\mathrm{diag}(\mathbf s))\,\mathrm{diag}(\mathbf s)^{-1}X - WX\|$ (`AWQ.md`, Eq. 4-5 of that paper). Wanda: through $\|X_j\|_2$ in the score $|W_{ij}|\cdot\|X_j\|_2$ (`ZipCal.md`). [FROM MEMORY] SparseGPT uses the same $XX^\top$ Hessian as GPTQ. Reading (mine): AWQ consumes a per-channel first moment and a one-dimensional search, GPTQ a full $d\times d$ second moment. That is a plausible reason AWQ is the less source-sensitive of the two among the four text sources in Table 2. It does not extend to random tokens, which cost the two about the same on the five-model average (0.72 for AWQ, 0.68 for GPTQ against C4) and cost AWQ more than GPTQ on Phi-2 (0.9 against 0.4) and OPT 6.7B (1.0 against 0.2).

**Text metrics for Sec. 6.3 (pp.7-8).**

- Perplexity: the mean, over the examples of a calibration set, of the example's perplexity under the model named in the table. The paper says only that it is computed for a given model; the uncompressed one is presumably meant. No formula is printed.
- Repetitions (after Welleck et al. 2020), for a dataset $\mathcal D$ of sequences $w$ of length $L$:

$$R = \frac{1}{|\mathcal D|\,L}\sum_{w\in\mathcal D}\sum_{i=1}^{L}\mathbb I\big(w_i \in w_{1:i-1}\big)$$

- Vocabulary coverage: distinct subword tokens present in the calibration set divided by the model's vocabulary size (stated in words, p.8).
- N-gram diversity (after Meister et al. 2023), with $n\in\{1,2,3,4\}$:

$$D = \frac{1}{N}\sum_{n=1}^{N}\frac{\#\,\text{unique } n\text{-grams}}{\#\,\text{total } n\text{-grams}}$$

- Zipf coefficient: the fitted exponent of the rank-frequency law; natural text is near 1 (p.8). The fitting procedure is not given.

Sanity check of these definitions against the uniform-random baseline (mine; vocabulary sizes are [FROM MEMORY]). Drawing $M = 128\times 2048 = 262{,}144$ tokens uniformly from $V_s$ sampleable tokens out of $|\mathcal V|$ gives expected coverage $\frac{V_s}{|\mathcal V|}\big(1 - e^{-M/V_s}\big)$ and expected within-sequence repetition about $L/(2V_s)$ for $L = 2048$:

| Model | Vocabulary size [FROM MEMORY] | Predicted Cov. | Printed Cov. | Predicted Rep. | Printed Rep. |
|---|---|---|---|---|---|
| Gemma 2B | 256,000 | 0.64 | 0.64 | 0.004 | 0.00 |
| Llama 3.1 8B | 128,256 | 0.87 | 0.87 | 0.008 | 0.01 |
| Phi-2 | about 50,300 | 0.99 | 0.99 | 0.020 | 0.02 |
| OPT 6.7B | 50,272 | 0.99 | 0.99 | 0.020 | 0.02 |
| Mistral 7B v0.3 | 32,768 | 1.00 if every token is sampleable; 0.98 if about 770 control tokens [FROM MEMORY] are excluded | 0.98 | 0.031 | 0.03 |

The match is consistent with Cov. being computed over the whole 128 x 2,048-token set and Rep. per 2,048-token sequence, both on subword tokens, and the Mistral value fits special tokens being excluded from sampling (p.4) but kept in the denominator. The same token-level reading does not reproduce Div. for the random baseline: in the row order of the table above it predicts about 0.91, 0.86, 0.80, 0.80, 0.78 against the printed 0.96, 0.91, 0.87, 0.87, 0.89 (Tables 4, 8). The unit (subword or word) and scope (per sequence or per set) of Div. and Zipf are not stated.

## Algorithm

The paper has no algorithm box. Figure 1 (p.1) is a schematic of the pipeline (pre-trained model, synthetic calibration data, post-training compression, quantized or pruned model) and carries no data. Reconstructed from Sec. 3.1-3.2 (pp.3-4) and Sec. 4.1 (p.4):

```
input : model M to be compressed, its tokenizer
        N = 128 examples, L = 2048 tokens each               # Sec 4.1
        t_initial, t_final, n                                # Sec 3.2; main results use t_initial = t_final = 1.0,
                                                             # the ablation uses n = 10
for s in 1..5:                                               # five distinct calibration sets
    for e in 1..N:
        x <- []
        while len(x) < L:
            g <- [BOS]                                       # no prompt, no prefix
            for i = 1, 2, ...:
                u   <- M(g).logits[last]
                t_i <- t_initial + (i/n)(t_final - t_initial)  if i <= n  else t_final
                if i == 1 and M in {Gemma, Mistral, Llama}:
                    restrict candidates to an English stop-word list (spaCy)   # multilingual models only
                w   <- sample from softmax(u / t_i)          # argmax when t_i = 0
                g.append(w)
                if w == EOS or len(x) + len(g) >= L: break
            x <- x ++ g                                      # short generations are concatenated
        calib[s][e] <- first L tokens of x
    run the unchanged compressor (AWQ | GPTQ | SparseGPT | Wanda) on calib[s]
```

Not specified in the PDF: whether each concatenated generation keeps its own BOS and EOS; how the stop-word restriction is applied (presumably a logit mask followed by renormalisation); whether the restriction applies to the first step of every concatenated generation or only to the first one of an example (the pseudocode above assumes every generation); whether examples are generated one by one, as in the pseudocode, or cut from one continuous stream of generations; top-k or top-p (none is mentioned, so plain ancestral sampling); generation batch size; seeds; whether the schedule index starts at 0 or 1.

The stop-word step exists because Gemma, Mistral and Llama were trained on multilingual data and would otherwise produce non-English text, which the authors consider unfair against English-only baselines and tasks (p.4). It is the one place where an external resource enters the method.

Cost: none reported. By construction one set costs $N \times L = 262{,}144$ autoregressive decoding steps of the full-precision model (mine), on top of the calibration forward passes that every source needs. Memory is that of full-precision inference. The only cost statements in the paper: everything ran on a single NVIDIA A100 80GB (App. A, p.15); the sample-count ablation was limited to the two smallest models for compute reasons (footnote 4, p.6); needing fewer examples would allow fewer forward passes or a larger batch (p.7).

## Experimental setup

- **Models (Sec. 4.2, p.4)**: Gemma 2B (2.5B trainable parameters counting the shared embeddings, footnote 2), Phi-2 2.7B, OPT 6.7B, Mistral 7B v0.3, Llama 3.1 8B. Base versus instruction-tuned is not stated; the samples in Tables 3 and 7 read as base-model text. Only OPT was pre-trained on publicly available datasets alone; for the others few details are disclosed. The training data of all five is reported to include public web documents, and Phi-2's relies on a substantial proportion of synthetic data generated with GPT-3.5 (p.4).
- **Compression (Sec. 4.3, p.5)**: AWQ and GPTQ at 4-bit weight quantization; SparseGPT and Wanda at 2:4 semi-structured (50%) sparsity. Stated reasons: 4-bit loses little and runs efficiently; 2:4 sparsity is accelerated on GPUs.
- **Which tensors**: weights only. Activations and the KV cache stay in full precision; nothing in the paper quantizes them. Group size 128 for both quantizers (Table 6). Not stated: whether embeddings and the LM head are quantized, and whether AWQ's grid is symmetric.
- **Hyperparameters (Table 6, p.15)**:

| Method | Hyperparameter | Value |
|---|---|---|
| AWQ | Bits per weight | 4 |
| AWQ | Clip step size | 0.05 |
| AWQ | Group size | 128 |
| AWQ | Maximum clip tokens | 64 |
| AWQ | Minimum clip ratio | 0.5 |
| AWQ | Scale step size | 0.1 |
| GPTQ | Bits per weight | 4 |
| GPTQ | Dampening | 0.01 |
| GPTQ | Descending activation order | Yes |
| GPTQ | Group size | 128 |
| GPTQ | Symmetric quantization | Yes |
| GPTQ | True sequential quantization | Yes |
| SparseGPT | Dampening | 0.01 |
| SparseGPT | Group size | 128 |
| SparseGPT | Sparsity | 2:4 |
| Wanda | Group size | 1 |
| Wanda | Sparsity | 2:4 |

  SparseGPT and Wanda use the original papers' settings; AWQ and GPTQ use the hyperparameters of their library implementations (App. C, p.15). For SparseGPT and Wanda the label Group size presumably means block size and comparison group; the PDF does not say.
- **Implementations (App. A, p.15)**: AWQ from the NVIDIA TensorRT Model Optimizer; GPTQ from AutoGPTQ; SparseGPT and Wanda from the Wanda authors' code; Hugging Face Transformers and Datasets; the EleutherAI evaluation harness.
- **Calibration sources (Sec. 4.1, p.4)**: C4; WikiText (Wikipedia articles rated Good or Featured); Vocabulary, tokens drawn uniformly from the model vocabulary with special tokens excluded; Cosmopedia, synthetic textbooks, blog posts and stories written by Mixtral 8x7B Instruct from curated topics; self-calibration.
- **Calibration size (p.4)**: 128 examples of 2,048 tokens. Five distinct sets per source, made by repeating the sampling; tables report mean and standard deviation over the five.
- **Self-calibration setting in the main table**: $t_{\text{initial}} = t_{\text{final}} = 1.0$ (p.5; Table 2 caption).
- **Evaluation (Sec. 4.4, p.5; App. B and Table 5, p.15)**: zero-shot accuracy on ten tasks, validation or test split as the harness implements it. Example counts: ARC-Easy 2,376; ARC-Challenge 1,172; BoolQ 3,270; HellaSwag 10,042; LAMBADA 5,153; OpenBookQA 500; PIQA 1,838; RTE 277; StoryCloze 1,511; WinoGrande 1,267. Mean is the unweighted average of the ten (verified by recomputation). The tasks are described as all zero-shot tasks from the original AWQ, GPTQ, SparseGPT and Wanda papers (p.5).
- **Baselines and number provenance**: every number is the authors' own run in one pipeline; nothing is copied from other papers. There is no RTN or other data-free row and no perplexity of compressed models.
- **Hardware**: a single NVIDIA A100 80GB (p.15).
- **Scale of the study (mine)**: Table 2 is 5 models x 4 methods x 5 sources x 5 sets = 500 compression runs; Figure 2 is 2 x 4 x 5 x 8 x 5 = 1,600; Figure 3 is 2 x 4 x 25 x 5 = 1,000. Each figure overlaps Table 2 at one setting. For Figure 3 the overlap is exact: all eight (1.0, 1.0) cells equal Table 2. For Figure 2 the n = 128 points (recovered, see Ablations) equal Table 2 at one decimal in 36 of 40 series; the other four are AWQ series and differ by 0.06-0.09, so the AWQ points of Figure 2 may come from separate runs.

## Results

### Table 2 (p.5): mean accuracy over ten tasks, mean±std over five calibration sets

Bold: self-calibration matches or exceeds every other source (the paper's bold). †: it matches or exceeds both other synthetic sources but not the best real source (the paper's highlight without bold).

| Method | Type | Calibration dataset | Gemma 2B | Phi-2 2.7B | OPT 6.7B | Mistral 7B | Llama 3.1 8B |
|---|---|---|---|---|---|---|---|
| none (uncompressed) | - | - | 60.7 | 65.8 | 57.4 | 67.4 | 67.8 |
| AWQ | Real | C4 | 59.5±0.2 | 65.4±0.2 | 57.6±0.1 | 67.1±0.0 | 66.9±0.2 |
| AWQ | Real | WikiText | 59.5±0.2 | 65.4±0.2 | 57.5±0.1 | 67.1±0.1 | 67.1±0.1 |
| AWQ | Synthetic | Vocabulary | 59.3±0.2 | 64.5±0.2 | 56.6±0.3 | 66.5±0.1 | 66.0±0.3 |
| AWQ | Synthetic | Cosmopedia | 59.8±0.2 | 65.3±0.2 | 57.6±0.1 | 67.0±0.2 | 66.9±0.3 |
| AWQ | Synthetic | Self-calibration (ours) | **59.8±0.4** | **65.4±0.2** | **57.6±0.1** | 67.0±0.2 † | 66.6±0.3 |
| GPTQ | Real | C4 | 58.7±0.4 | 64.7±0.3 | 56.8±0.2 | 66.8±0.3 | 66.9±0.3 |
| GPTQ | Real | WikiText | 58.6±0.3 | 64.6±0.2 | 56.9±0.1 | 66.9±0.3 | 66.6±0.3 |
| GPTQ | Synthetic | Vocabulary | 57.9±0.3 | 64.3±0.2 | 56.6±0.3 | 66.0±0.1 | 65.7±0.1 |
| GPTQ | Synthetic | Cosmopedia | 58.5±0.3 | 64.3±0.1 | 56.8±0.1 | 66.6±0.2 | 66.9±0.1 |
| GPTQ | Synthetic | Self-calibration (ours) | **59.9±0.3** | **65.0±0.3** | **56.9±0.2** | 65.9±0.2 | 66.1±0.3 |
| SparseGPT | Real | C4 | 49.7±0.8 | 54.3±0.3 | 52.8±0.2 | 57.3±0.3 | 54.8±0.3 |
| SparseGPT | Real | WikiText | 48.3±0.2 | 53.3±0.5 | 51.6±0.2 | 55.5±0.3 | 52.6±0.4 |
| SparseGPT | Synthetic | Vocabulary | 43.4±0.3 | 50.1±0.2 | 47.7±0.2 | 53.0±0.4 | 47.3±0.4 |
| SparseGPT | Synthetic | Cosmopedia | 47.7±0.3 | 52.3±0.2 | 50.9±0.2 | 55.1±0.3 | 50.9±0.3 |
| SparseGPT | Synthetic | Self-calibration (ours) | **50.8±0.2** | **56.4±0.3** | 52.7±0.3 † | 56.8±0.3 † | 53.8±0.4 † |
| Wanda | Real | C4 | 44.2±0.2 | 50.4±0.4 | 50.6±0.2 | 53.7±0.3 | 49.0±0.3 |
| Wanda | Real | WikiText | 44.8±0.4 | 49.9±0.2 | 49.2±0.2 | 53.4±0.2 | 49.2±0.1 |
| Wanda | Synthetic | Vocabulary | 42.1±0.4 | 47.0±0.3 | 43.2±0.1 | 48.4±0.2 | 44.7±0.3 |
| Wanda | Synthetic | Cosmopedia | 44.5±0.2 | 49.4±0.4 | 48.7±0.2 | 52.7±0.2 | 47.7±0.2 |
| Wanda | Synthetic | Self-calibration (ours) | **45.2±0.3** | **51.5±0.7** | **50.7±0.2** | 53.5±0.1 † | 49.1±0.1 † |

### The paper's reading of Table 2, checked against the table

1. Self-calibration matches or exceeds both other synthetic sources in 17 of 20 cells (p.5). Confirmed by recount. All three misses are quantization: AWQ on Llama 3.1 8B (66.6 against Cosmopedia 66.9), GPTQ on Mistral 7B (65.9 against 66.6), GPTQ on Llama 3.1 8B (66.1 against 66.9). That is 7 of 10 for quantization and 10 of 10 for pruning. Of the seven, three are ties at one decimal (AWQ on Gemma, OPT, Mistral).
2. For Gemma 2B, Phi-2 and OPT 6.7B it has the highest mean in all but one of twelve cells (pp.5-6). Confirmed as matches-or-exceeds, 11 of 12; four of the eleven are ties with another source (AWQ Gemma with Cosmopedia; AWQ Phi-2 with C4 and WikiText; AWQ OPT with C4 and Cosmopedia; GPTQ OPT with WikiText). The exception is SparseGPT on OPT (52.7 against C4 52.8).
3. For Mistral 7B and Llama 3.1 8B it does not beat real data, and it matches or beats Cosmopedia in five of eight cells (p.6). Confirmed. The five are the four pruning cells and one AWQ tie. For quantization on these two models it is below both real sources in all four cells and below Cosmopedia in three. The first half of the statement holds against the better real source only: in the four pruning cells self-calibration lies between the two real sources, above WikiText in three (SparseGPT on both models, Wanda on Mistral 7B) and above C4 in one (Wanda on Llama 3.1 8B).
4. Pruning benefits most and quantization is less sensitive to the source (p.6). Supported; see the spread table below. The Gemma 2B ranges quoted in the text (0.6, 2.0, 7.5, 3.2) recompute to 0.5, 2.0, 7.4, 3.1 from the printed means, presumably rounding. The paper presents the lower sensitivity of quantization as corroborating an earlier study by two of its authors, Williams and Aletras 2024 (p.6).
5. Random Vocabulary gives the lowest accuracy for every model and method (p.6). Not exactly. For GPTQ on Mistral 7B, self-calibration is the lowest source (65.9±0.2 against Vocabulary 66.0±0.1; Tables 2 and 12), and for GPTQ on Phi-2, Vocabulary ties with Cosmopedia at 64.3. It holds in the other 18 cells. The quoted Phi-2 penalties against C4 (0.9, 0.5, 4.2, 3.4) recompute to 0.9, 0.4, 4.2, 3.4.
6. The abstract says the approach is "frequently outperforming even using real data" (abstract, p.1). Counted against the better of C4 and WikiText: 8 strict wins, 3 ties, 9 losses over 20 cells; quantization alone 3, 3, 4; pruning alone 5, 0, 5. Every win and tie is on Gemma 2B, Phi-2 or OPT 6.7B. Counted against one real source at a time the picture is kinder: 10 wins, 2 ties and 8 losses against C4, and 13, 2 and 5 against WikiText, with four of the eight Mistral 7B and Llama 3.1 8B cells (all pruning) above one of the two. The abstract does not say which comparison it means.

### Derived summaries (mine, from Table 2)

Five-model average of each source:

| Method | Uncompressed | C4 | WikiText | Vocabulary | Cosmopedia | Self-calibration |
|---|---|---|---|---|---|---|
| AWQ | 63.82 | 63.30 | 63.32 | 62.58 | 63.32 | 63.28 |
| GPTQ | 63.82 | 62.78 | 62.72 | 62.10 | 62.62 | 62.76 |
| SparseGPT | 63.82 | 53.78 | 52.26 | 48.30 | 51.38 | 54.10 |
| Wanda | 63.82 | 49.58 | 49.30 | 45.08 | 48.60 | 50.00 |

Spread across sources (max minus min of the source means): all five sources / without Vocabulary:

| Method | Gemma 2B | Phi-2 2.7B | OPT 6.7B | Mistral 7B | Llama 3.1 8B |
|---|---|---|---|---|---|
| AWQ | 0.5 / 0.3 | 0.9 / 0.1 | 1.0 / 0.1 | 0.6 / 0.1 | 1.1 / 0.5 |
| GPTQ | 2.0 / 1.4 | 0.7 / 0.7 | 0.3 / 0.1 | 1.0 / 1.0 | 1.2 / 0.8 |
| SparseGPT | 7.4 / 3.1 | 6.3 / 4.1 | 5.1 / 1.9 | 4.3 / 2.2 | 7.5 / 3.9 |
| Wanda | 3.1 / 1.0 | 4.5 / 2.1 | 7.5 / 2.0 | 5.3 / 1.0 | 4.5 / 1.5 |

Self-calibration minus the better of C4 and WikiText:

| Method | Gemma 2B | Phi-2 2.7B | OPT 6.7B | Mistral 7B | Llama 3.1 8B |
|---|---|---|---|---|---|
| AWQ | +0.3 | 0.0 | 0.0 | -0.1 | -0.5 |
| GPTQ | +1.2 | +0.3 | 0.0 | -1.0 | -0.8 |
| SparseGPT | +1.1 | +2.1 | -0.1 | -0.5 | -1.0 |
| Wanda | +0.4 | +1.1 | +0.1 | -0.2 | -0.1 |

What these say for a PTQ reader:

- The sign of the last table is fixed by the model, not the method: non-negative for Gemma 2B and Phi-2 under all four compressors, within ±0.1 for OPT 6.7B, negative for Mistral 7B and Llama 3.1 8B under all four. The paper notes the split (pp.5-6) but offers no explanation.
- AWQ at W4 barely cares what text it sees: the four text sources agree to within 0.04 on the five-model average, and to within 0.1 to 0.5 per model. Random tokens cost 0.7 on average and 0.2 to 1.0 per model against C4.
- GPTQ at W4: self-calibration equals C4 on the five-model average (62.76 against 62.78), which hides +1.2 on Gemma 2B and -0.9 and -0.8 on Mistral 7B and Llama 3.1 8B (-1.0 on Mistral 7B against WikiText, the better real source there). On those two models self-calibration's loss relative to the uncompressed model is 1.5 and 1.7 points against 0.6 and 0.9 with C4.
- The loss from compression explains the sensitivity gap: with C4, W4 quantization costs at most 2.0 points while 2:4 pruning costs 4.6 to 18.8, so pruning leaves far more for the calibration set to change.
- Significance, back of envelope: a Welch-style t with n = 5 per source and the printed std taken as a sample std gives GPTQ Gemma +1.2 (t about 5.4), GPTQ Mistral -1.0 against WikiText (t about -6.2), GPTQ Llama -0.8 (t about -4.2), AWQ Llama -0.5 against WikiText (t about -3.5). The other AWQ gaps and GPTQ on Phi-2 are below 2. This ignores evaluation-set sampling error, which I estimate at about 0.45 points on the ten-task mean from the Table 5 sizes (binomial, tasks treated as independent; RTE alone is about 2.9 points per run). That figure is the error of one mean. All sources are scored on the same test items, so the error of a source-to-source difference depends on how many items flip between two compressed models, which the paper does not report.

### Complete per-task results (Appendix E, pp.17-19)

Columns: ARC-Easy, ARC-Challenge, BoolQ, HellaSwag, LAMBADA, OpenBookQA, PIQA, RTE, StoryCloze, WinoGrande, Mean. Cells are mean±std over five calibration sets.

**Table 9 (p.17), Gemma 2B**

| Method | Dataset | ARC-e | ARC-c | BoolQ | HS | LMBD | OBQA | PIQA | RTE | SC | WG | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | - | 74.1 | 40.4 | 69.7 | 52.8 | 58.3 | 30.8 | 77.2 | 64.3 | 74.9 | 64.6 | 60.7 |
| AWQ | C4 | 73.4±0.1 | 39.4±0.6 | 67.8±0.3 | 51.4±0.1 | 59.6±1.1 | 29.2±0.6 | 76.8±0.1 | 59.1±2.3 | 74.0±0.4 | 64.1±0.4 | 59.5±0.2 |
| AWQ | WikiText | 73.4±0.4 | 39.5±0.8 | 68.0±1.5 | 51.5±0.0 | 59.1±1.2 | 29.4±0.6 | 76.6±0.3 | 58.6±1.7 | 74.0±0.3 | 64.7±0.5 | 59.5±0.2 |
| AWQ | Vocabulary | 72.1±0.3 | 39.6±0.4 | 67.1±1.0 | 51.2±0.1 | 57.3±0.1 | 29.0±0.8 | 75.9±0.5 | 61.2±1.3 | 74.5±0.2 | 64.5±0.2 | 59.3±0.2 |
| AWQ | Cosmopedia | 73.4±0.4 | 39.5±0.6 | 68.3±0.9 | 51.3±0.1 | 60.5±0.8 | 29.4±1.0 | 76.8±0.2 | 60.0±1.5 | 74.1±0.3 | 64.7±0.5 | 59.8±0.2 |
| AWQ | Self-calibration | 73.3±0.2 | 40.6±0.4 | 68.6±0.2 | 51.9±0.2 | 59.5±0.6 | 28.8±0.2 | 76.6±0.3 | 60.5±3.0 | 74.1±0.3 | 63.6±0.3 | 59.8±0.4 |
| GPTQ | C4 | 72.8±0.7 | 38.4±0.8 | 68.7±1.4 | 50.9±0.2 | 54.9±1.7 | 27.8±1.1 | 76.1±0.3 | 60.6±2.8 | 73.6±0.4 | 63.1±0.7 | 58.7±0.4 |
| GPTQ | WikiText | 71.3±0.8 | 37.2±0.4 | 67.3±0.8 | 51.3±0.2 | 55.3±0.3 | 29.0±0.9 | 76.0±0.4 | 61.8±1.8 | 73.4±0.4 | 63.4±0.4 | 58.6±0.3 |
| GPTQ | Vocabulary | 70.8±1.0 | 36.3±0.7 | 69.1±0.7 | 50.3±0.3 | 53.2±1.8 | 29.1±0.9 | 75.9±0.3 | 58.3±1.4 | 72.3±0.5 | 63.6±0.7 | 57.9±0.3 |
| GPTQ | Cosmopedia | 72.8±0.9 | 38.1±0.5 | 68.1±0.6 | 51.2±0.4 | 54.0±1.2 | 29.2±2.1 | 75.3±0.6 | 59.0±2.3 | 73.9±0.5 | 63.6±1.0 | 58.5±0.3 |
| GPTQ | Self-calibration | 73.5±0.8 | 40.0±0.4 | 68.8±0.8 | 52.0±0.1 | 57.6±1.2 | 29.6±0.7 | 76.6±0.3 | 61.7±2.5 | 74.0±0.5 | 65.1±0.7 | 59.9±0.3 |
| SparseGPT | C4 | 60.2±1.1 | 25.9±1.2 | 63.4±0.9 | 39.9±0.3 | 39.7±2.2 | 21.3±1.2 | 70.0±0.3 | 55.7±2.9 | 64.0±0.3 | 57.0±1.1 | 49.7±0.8 |
| SparseGPT | WikiText | 58.0±0.9 | 25.5±0.6 | 62.8±0.6 | 37.6±0.1 | 37.0±1.4 | 20.8±0.9 | 67.2±0.5 | 55.7±0.5 | 62.3±0.5 | 55.8±1.0 | 48.3±0.2 |
| SparseGPT | Vocabulary | 52.0±0.9 | 21.1±0.5 | 61.8±0.4 | 33.5±0.1 | 16.5±0.4 | 18.1±0.9 | 66.5±0.6 | 53.0±0.5 | 56.5±0.3 | 54.6±1.1 | 43.4±0.3 |
| SparseGPT | Cosmopedia | 60.1±1.0 | 25.7±0.7 | 62.2±0.1 | 37.8±0.3 | 29.6±1.4 | 19.8±0.9 | 68.1±0.5 | 56.3±1.9 | 61.2±0.6 | 55.9±0.9 | 47.7±0.3 |
| SparseGPT | Self-calibration | 63.0±0.5 | 28.0±0.8 | 62.7±0.3 | 40.5±0.2 | 38.1±1.2 | 22.1±0.5 | 70.7±0.7 | 57.5±1.5 | 66.7±0.2 | 59.0±0.7 | 50.8±0.2 |
| Wanda | C4 | 54.9±0.6 | 24.6±0.6 | 53.7±2.8 | 36.4±0.1 | 19.8±0.3 | 17.0±0.2 | 66.5±0.5 | 54.6±1.6 | 59.1±0.3 | 55.5±0.3 | 44.2±0.2 |
| Wanda | WikiText | 54.4±0.5 | 23.9±0.5 | 60.6±1.4 | 35.8±0.2 | 20.2±0.9 | 17.2±0.9 | 66.4±0.2 | 55.6±1.4 | 58.9±0.3 | 55.4±0.5 | 44.8±0.4 |
| Wanda | Vocabulary | 51.0±0.4 | 22.1±0.3 | 54.4±2.7 | 33.8±0.1 | 13.4±0.4 | 16.3±1.1 | 65.8±0.2 | 51.6±1.8 | 57.7±0.3 | 54.7±0.6 | 42.1±0.4 |
| Wanda | Cosmopedia | 54.4±0.8 | 24.4±0.6 | 62.1±0.2 | 35.8±0.2 | 16.6±0.3 | 16.8±0.6 | 66.4±0.5 | 55.1±0.5 | 57.5±0.3 | 55.9±0.6 | 44.5±0.2 |
| Wanda | Self-calibration | 56.4±0.2 | 25.6±0.4 | 51.8±1.4 | 37.2±0.1 | 23.1±0.3 | 19.6±0.5 | 67.5±0.4 | 53.9±1.0 | 61.2±0.3 | 56.1±0.6 | 45.2±0.3 |

**Table 10 (p.17), Phi-2 2.7B**

| Method | Dataset | ARC-e | ARC-c | BoolQ | HS | LMBD | OBQA | PIQA | RTE | SC | WG | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | - | 79.8 | 53.0 | 83.4 | 55.8 | 49.8 | 40.2 | 78.6 | 62.5 | 79.3 | 75.8 | 65.8 |
| AWQ | C4 | 80.2±0.3 | 51.7±0.4 | 82.3±0.2 | 54.8±0.1 | 47.6±0.4 | 39.8±0.6 | 78.9±0.3 | 65.5±0.7 | 77.7±0.3 | 75.8±0.6 | 65.4±0.2 |
| AWQ | WikiText | 80.4±0.2 | 51.4±0.7 | 83.1±0.2 | 54.6±0.1 | 47.1±0.5 | 39.0±0.8 | 78.9±0.1 | 65.1±1.2 | 77.7±0.2 | 76.2±0.4 | 65.4±0.2 |
| AWQ | Vocabulary | 80.1±0.2 | 50.8±0.4 | 78.7±0.5 | 54.0±0.1 | 45.9±0.3 | 39.5±0.8 | 78.6±0.4 | 65.9±1.3 | 76.6±0.2 | 75.4±0.7 | 64.5±0.2 |
| AWQ | Cosmopedia | 80.2±0.2 | 51.0±0.5 | 81.7±0.5 | 54.7±0.1 | 46.8±0.1 | 39.5±0.6 | 78.3±0.0 | 66.8±1.4 | 77.7±0.2 | 75.8±0.6 | 65.3±0.2 |
| AWQ | Self-calibration | 80.6±0.3 | 51.1±0.3 | 82.9±0.1 | 54.7±0.1 | 47.5±0.2 | 39.3±0.3 | 78.1±0.2 | 65.8±0.8 | 78.1±0.5 | 75.6±0.7 | 65.4±0.2 |
| GPTQ | C4 | 79.6±0.1 | 50.9±0.8 | 82.3±0.7 | 54.5±0.1 | 46.8±0.6 | 38.9±0.7 | 78.4±0.3 | 62.1±1.6 | 78.2±0.4 | 75.6±0.9 | 64.7±0.3 |
| GPTQ | WikiText | 79.5±0.3 | 50.4±0.6 | 80.8±0.6 | 54.2±0.1 | 46.7±0.4 | 39.1±0.7 | 78.0±0.6 | 64.0±1.3 | 78.0±0.4 | 75.3±0.6 | 64.6±0.2 |
| GPTQ | Vocabulary | 79.3±0.3 | 50.3±0.9 | 80.1±1.5 | 53.9±0.2 | 45.6±0.6 | 38.5±1.6 | 77.9±0.3 | 64.1±1.0 | 77.7±0.2 | 75.1±0.8 | 64.3±0.2 |
| GPTQ | Cosmopedia | 79.5±0.4 | 50.4±0.3 | 80.9±1.1 | 54.4±0.1 | 45.8±0.6 | 38.6±0.6 | 78.2±0.5 | 63.4±0.9 | 77.5±0.5 | 74.7±0.8 | 64.3±0.1 |
| GPTQ | Self-calibration | 79.6±0.3 | 51.6±0.6 | 82.0±0.7 | 54.6±0.2 | 46.9±0.8 | 39.0±0.4 | 77.9±0.3 | 64.5±0.8 | 78.2±0.6 | 75.6±0.7 | 65.0±0.3 |
| SparseGPT | C4 | 69.3±0.6 | 35.1±0.8 | 67.5±1.1 | 42.1±0.4 | 32.6±0.6 | 27.7±0.9 | 72.0±1.0 | 59.2±2.0 | 69.0±0.3 | 68.6±0.4 | 54.3±0.3 |
| SparseGPT | WikiText | 69.6±0.7 | 35.1±1.0 | 63.1±0.7 | 40.6±0.3 | 33.3±0.3 | 27.4±0.4 | 71.3±0.7 | 57.4±5.1 | 68.2±0.2 | 67.5±0.8 | 53.3±0.5 |
| SparseGPT | Vocabulary | 67.1±0.3 | 32.3±0.5 | 64.4±0.6 | 37.8±0.1 | 20.8±0.7 | 23.3±0.8 | 71.2±0.5 | 57.7±2.2 | 64.0±0.2 | 62.7±1.3 | 50.1±0.2 |
| SparseGPT | Cosmopedia | 70.5±1.0 | 37.2±0.8 | 64.6±0.9 | 40.6±0.3 | 24.0±0.5 | 27.6±1.2 | 71.2±0.4 | 56.0±1.9 | 66.0±0.4 | 65.8±0.9 | 52.3±0.2 |
| SparseGPT | Self-calibration | 71.2±0.3 | 37.7±0.5 | 73.4±1.0 | 41.6±0.3 | 31.6±0.8 | 32.1±0.8 | 72.0±0.5 | 65.5±2.8 | 71.0±0.4 | 68.2±0.5 | 56.4±0.3 |
| Wanda | C4 | 68.1±0.4 | 33.7±0.6 | 64.6±2.3 | 39.0±0.2 | 18.9±0.6 | 25.4±0.7 | 70.6±0.3 | 50.5±2.0 | 66.0±0.3 | 66.9±0.6 | 50.4±0.4 |
| Wanda | WikiText | 67.2±0.2 | 33.3±0.5 | 64.0±1.8 | 38.1±0.1 | 18.9±0.8 | 26.4±0.7 | 70.1±0.2 | 51.0±0.6 | 65.6±0.4 | 64.3±0.5 | 49.9±0.2 |
| Wanda | Vocabulary | 65.4±0.4 | 31.7±0.5 | 56.0±1.7 | 36.6±0.2 | 13.0±0.4 | 24.5±0.6 | 69.7±0.6 | 51.6±1.8 | 62.2±0.6 | 59.5±0.6 | 47.0±0.3 |
| Wanda | Cosmopedia | 66.0±0.9 | 31.5±0.7 | 66.6±2.1 | 38.2±0.2 | 16.6±0.7 | 23.5±0.5 | 69.5±0.4 | 53.9±2.1 | 64.3±0.5 | 64.4±0.4 | 49.4±0.4 |
| Wanda | Self-calibration | 67.6±0.3 | 35.1±0.6 | 68.8±2.0 | 39.5±0.1 | 18.7±0.5 | 25.8±0.4 | 70.1±0.3 | 59.1±3.5 | 65.7±0.3 | 64.9±1.3 | 51.5±0.7 |

**Table 11 (p.18), OPT 6.7B**

| Method | Dataset | ARC-e | ARC-c | BoolQ | HS | LMBD | OBQA | PIQA | RTE | SC | WG | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | - | 65.6 | 30.5 | 66.1 | 50.5 | 63.3 | 27.6 | 76.3 | 55.2 | 73.6 | 65.2 | 57.4 |
| AWQ | C4 | 65.6±0.1 | 30.8±0.2 | 65.7±0.5 | 50.1±0.0 | 63.5±0.1 | 27.4±0.2 | 76.8±0.2 | 56.7±0.9 | 74.0±0.3 | 65.0±0.3 | 57.6±0.1 |
| AWQ | WikiText | 65.5±0.2 | 30.8±0.4 | 65.9±0.5 | 50.1±0.0 | 63.8±0.2 | 27.1±0.4 | 76.4±0.1 | 56.0±0.9 | 74.1±0.2 | 65.1±0.5 | 57.5±0.1 |
| AWQ | Vocabulary | 64.9±0.4 | 31.0±0.3 | 62.5±2.2 | 49.8±0.1 | 59.3±1.8 | 27.6±0.4 | 76.2±0.3 | 57.0±1.4 | 73.4±0.2 | 64.3±0.5 | 56.6±0.3 |
| AWQ | Cosmopedia | 65.4±0.1 | 31.0±0.2 | 66.0±0.5 | 50.0±0.1 | 64.0±0.3 | 27.5±0.4 | 76.8±0.3 | 56.3±0.4 | 74.1±0.2 | 65.1±0.5 | 57.6±0.1 |
| AWQ | Self-calibration | 65.8±0.2 | 30.9±0.3 | 65.6±0.4 | 50.2±0.1 | 63.6±0.2 | 26.9±0.5 | 77.1±0.2 | 56.8±0.7 | 73.9±0.2 | 64.9±0.4 | 57.6±0.1 |
| GPTQ | C4 | 64.9±0.2 | 30.4±0.3 | 65.3±1.0 | 49.6±0.1 | 62.8±0.3 | 26.5±0.5 | 75.9±0.1 | 54.2±1.1 | 73.2±0.2 | 64.7±0.5 | 56.8±0.2 |
| GPTQ | WikiText | 64.7±0.3 | 30.6±0.2 | 65.5±0.4 | 49.7±0.1 | 62.8±0.2 | 26.9±0.4 | 76.1±0.3 | 55.1±0.7 | 73.2±0.3 | 64.6±0.4 | 56.9±0.1 |
| GPTQ | Vocabulary | 65.0±0.5 | 30.7±0.4 | 64.4±2.0 | 49.8±0.1 | 60.4±1.8 | 27.2±0.4 | 76.1±0.3 | 55.5±1.2 | 72.7±0.3 | 64.1±0.6 | 56.6±0.3 |
| GPTQ | Cosmopedia | 65.1±0.3 | 30.2±0.6 | 64.8±0.7 | 49.6±0.1 | 62.5±0.4 | 27.2±0.4 | 75.5±0.3 | 55.3±0.8 | 73.3±0.3 | 64.5±0.4 | 56.8±0.1 |
| GPTQ | Self-calibration | 65.5±0.2 | 30.3±0.7 | 65.1±0.4 | 49.8±0.0 | 62.3±0.5 | 26.9±0.4 | 76.0±0.3 | 55.2±1.2 | 73.2±0.2 | 64.7±0.5 | 56.9±0.2 |
| SparseGPT | C4 | 59.6±0.3 | 25.4±0.7 | 63.0±0.4 | 43.2±0.1 | 55.2±0.8 | 23.9±0.5 | 72.4±0.6 | 53.1±0.4 | 70.0±0.3 | 61.8±0.5 | 52.8±0.2 |
| SparseGPT | WikiText | 59.1±0.9 | 26.2±0.5 | 62.1±0.1 | 41.3±0.2 | 50.6±0.5 | 24.4±0.4 | 70.1±0.6 | 52.9±0.5 | 68.1±0.2 | 61.3±1.5 | 51.6±0.2 |
| SparseGPT | Vocabulary | 54.4±0.5 | 22.8±0.4 | 62.4±0.3 | 38.4±0.1 | 38.1±1.2 | 17.7±0.5 | 70.3±0.5 | 52.6±0.5 | 63.9±0.5 | 56.3±1.1 | 47.7±0.2 |
| SparseGPT | Cosmopedia | 59.9±0.6 | 26.3±0.6 | 62.2±0.0 | 42.3±0.3 | 41.6±0.7 | 24.8±0.6 | 71.9±0.4 | 53.1±0.4 | 67.4±0.7 | 60.0±0.8 | 50.9±0.2 |
| SparseGPT | Self-calibration | 58.6±0.4 | 25.8±0.8 | 65.3±0.9 | 42.2±0.2 | 55.6±0.5 | 23.9±0.4 | 71.9±0.6 | 52.6±1.1 | 69.7±0.4 | 60.9±0.6 | 52.7±0.3 |
| Wanda | C4 | 56.7±0.5 | 24.7±0.4 | 62.3±0.1 | 41.6±0.1 | 43.9±0.2 | 23.2±0.9 | 71.2±0.3 | 53.7±0.3 | 68.4±0.4 | 60.2±0.7 | 50.6±0.2 |
| Wanda | WikiText | 56.0±0.1 | 24.8±0.4 | 62.2±0.0 | 39.6±0.2 | 40.2±0.4 | 21.5±0.8 | 69.8±0.4 | 53.1±0.3 | 66.4±0.4 | 58.7±0.4 | 49.2±0.2 |
| Wanda | Vocabulary | 47.4±0.2 | 20.4±0.4 | 62.2±0.0 | 33.4±0.1 | 22.4±0.4 | 14.4±0.1 | 66.6±0.1 | 53.9±1.4 | 58.7±0.3 | 52.8±0.7 | 43.2±0.1 |
| Wanda | Cosmopedia | 57.0±0.1 | 24.7±0.3 | 62.2±0.0 | 40.7±0.2 | 31.0±0.7 | 23.0±0.5 | 70.9±0.4 | 52.7±0.0 | 66.0±0.5 | 58.5±0.4 | 48.7±0.2 |
| Wanda | Self-calibration | 56.3±0.2 | 24.6±0.3 | 64.1±0.4 | 41.3±0.1 | 45.7±0.5 | 21.5±0.3 | 70.8±0.4 | 53.9±0.3 | 68.3±0.3 | 60.1±0.7 | 50.7±0.2 |

**Table 12 (p.18), Mistral 7B**

| Method | Dataset | ARC-e | ARC-c | BoolQ | HS | LMBD | OBQA | PIQA | RTE | SC | WG | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | - | 79.6 | 48.7 | 82.4 | 60.9 | 69.2 | 33.6 | 80.3 | 67.9 | 78.3 | 73.6 | 67.4 |
| AWQ | C4 | 79.3±0.0 | 48.1±0.2 | 81.6±0.4 | 59.9±0.1 | 68.1±0.4 | 33.6±0.6 | 79.7±0.2 | 69.2±0.4 | 78.3±0.1 | 72.9±0.2 | 67.1±0.0 |
| AWQ | WikiText | 79.4±0.3 | 48.0±0.6 | 81.8±0.4 | 60.0±0.1 | 68.1±0.2 | 33.7±0.4 | 79.9±0.2 | 69.1±0.8 | 78.5±0.3 | 72.4±0.5 | 67.1±0.1 |
| AWQ | Vocabulary | 79.3±0.3 | 48.3±0.2 | 79.3±0.5 | 59.9±0.1 | 67.1±0.6 | 33.4±0.5 | 79.7±0.1 | 67.4±0.5 | 77.8±0.4 | 72.3±0.7 | 66.5±0.1 |
| AWQ | Cosmopedia | 79.3±0.3 | 48.6±0.1 | 81.6±0.4 | 60.0±0.1 | 67.6±0.2 | 34.0±0.5 | 79.4±0.2 | 67.5±1.2 | 78.9±0.2 | 72.8±0.4 | 67.0±0.2 |
| AWQ | Self-calibration | 79.1±0.2 | 47.9±0.9 | 81.8±0.3 | 60.0±0.1 | 68.0±0.2 | 34.2±0.5 | 80.1±0.2 | 68.2±1.2 | 78.5±0.2 | 72.7±0.3 | 67.0±0.2 |
| GPTQ | C4 | 79.0±0.3 | 48.0±0.5 | 81.8±0.7 | 60.0±0.2 | 68.0±0.6 | 32.7±0.2 | 80.1±0.3 | 67.1±2.1 | 78.3±0.3 | 73.1±0.5 | 66.8±0.3 |
| GPTQ | WikiText | 79.1±0.4 | 47.9±0.5 | 82.1±0.5 | 60.1±0.1 | 68.0±0.5 | 32.2±0.7 | 80.0±0.3 | 67.5±1.7 | 78.4±0.4 | 73.4±0.4 | 66.9±0.3 |
| GPTQ | Vocabulary | 78.4±0.4 | 47.1±1.0 | 81.6±0.3 | 59.9±0.1 | 67.0±0.6 | 32.5±0.6 | 79.7±0.2 | 63.9±1.7 | 77.2±0.2 | 72.5±0.5 | 66.0±0.1 |
| GPTQ | Cosmopedia | 79.1±0.3 | 47.1±0.5 | 81.5±0.6 | 60.0±0.1 | 67.9±0.2 | 32.0±0.4 | 80.2±0.3 | 66.7±2.1 | 78.1±0.4 | 73.1±0.4 | 66.6±0.2 |
| GPTQ | Self-calibration | 78.3±0.3 | 46.8±0.5 | 80.7±0.9 | 59.9±0.2 | 66.9±0.6 | 32.0±0.6 | 79.4±0.4 | 63.0±0.7 | 78.3±0.2 | 73.1±0.4 | 65.9±0.2 |
| SparseGPT | C4 | 67.4±0.7 | 34.3±0.8 | 75.2±0.9 | 46.7±0.3 | 53.9±0.6 | 23.9±0.5 | 73.3±0.7 | 60.3±1.9 | 71.8±0.5 | 66.3±0.9 | 57.3±0.3 |
| SparseGPT | WikiText | 67.2±0.4 | 33.3±0.5 | 64.3±0.2 | 45.2±0.2 | 54.0±0.5 | 23.1±0.4 | 71.3±0.3 | 60.1±2.5 | 70.4±0.4 | 66.3±0.6 | 55.5±0.3 |
| SparseGPT | Vocabulary | 62.5±1.4 | 30.0±0.8 | 71.0±0.6 | 44.5±0.2 | 42.7±0.4 | 20.2±0.6 | 71.5±0.3 | 56.9±2.9 | 68.6±0.3 | 62.2±0.9 | 53.0±0.4 |
| SparseGPT | Cosmopedia | 69.5±0.4 | 35.4±0.7 | 66.4±0.8 | 45.6±0.3 | 42.9±0.8 | 24.2±0.7 | 71.7±0.2 | 60.7±3.7 | 69.5±0.5 | 64.9±0.5 | 55.1±0.3 |
| SparseGPT | Self-calibration | 65.9±0.5 | 32.2±0.8 | 76.0±0.9 | 46.7±0.1 | 51.7±0.8 | 23.2±0.5 | 73.1±0.6 | 60.5±1.0 | 72.5±0.2 | 66.5±0.4 | 56.8±0.3 |
| Wanda | C4 | 64.3±0.4 | 30.5±0.6 | 70.4±0.6 | 44.3±0.1 | 42.3±0.3 | 21.2±0.6 | 71.9±0.3 | 56.4±2.0 | 70.8±0.3 | 64.5±0.5 | 53.7±0.3 |
| Wanda | WikiText | 64.8±0.6 | 31.0±0.5 | 66.1±0.8 | 43.5±0.1 | 44.5±0.2 | 21.6±0.4 | 70.7±0.2 | 58.6±1.1 | 70.0±0.2 | 63.6±0.5 | 53.4±0.2 |
| Wanda | Vocabulary | 58.4±0.5 | 26.1±0.2 | 64.3±0.7 | 39.5±0.2 | 29.8±0.3 | 17.8±0.6 | 69.7±0.1 | 54.6±1.4 | 64.4±0.2 | 59.0±0.7 | 48.4±0.2 |
| Wanda | Cosmopedia | 65.5±0.2 | 32.4±0.2 | 65.1±0.6 | 43.6±0.1 | 37.6±0.3 | 21.0±0.7 | 70.7±0.3 | 58.1±1.6 | 69.3±0.2 | 63.4±0.5 | 52.7±0.2 |
| Wanda | Self-calibration | 63.7±0.3 | 30.0±0.6 | 68.6±1.4 | 44.3±0.1 | 41.7±0.3 | 20.6±0.7 | 71.6±0.4 | 58.9±0.6 | 70.8±0.3 | 64.8±0.4 | 53.5±0.1 |

**Table 13 (p.19), Llama 3.1 8B**

| Method | Dataset | ARC-e | ARC-c | BoolQ | HS | LMBD | OBQA | PIQA | RTE | SC | WG | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | - | 81.4 | 51.5 | 82.2 | 60.0 | 67.1 | 33.4 | 80.0 | 70.0 | 78.2 | 74.0 | 67.8 |
| AWQ | C4 | 80.7±0.6 | 50.3±0.6 | 79.9±0.6 | 58.6±0.1 | 66.1±0.8 | 34.6±0.4 | 79.5±0.4 | 68.3±0.9 | 77.3±0.3 | 73.4±0.4 | 66.9±0.2 |
| AWQ | WikiText | 80.4±0.3 | 50.4±0.9 | 81.3±0.8 | 58.8±0.1 | 65.6±0.2 | 34.5±0.3 | 79.5±0.2 | 68.6±0.5 | 77.7±0.5 | 73.8±0.3 | 67.1±0.1 |
| AWQ | Vocabulary | 80.3±0.4 | 49.0±1.0 | 80.0±0.5 | 58.2±0.2 | 63.4±0.4 | 34.1±0.8 | 79.2±0.2 | 66.3±0.9 | 76.6±0.2 | 72.3±0.2 | 66.0±0.3 |
| AWQ | Cosmopedia | 81.1±0.1 | 50.3±0.7 | 81.0±0.5 | 58.8±0.1 | 65.4±0.5 | 34.7±0.5 | 79.6±0.2 | 67.1±2.3 | 77.6±0.4 | 73.0±0.5 | 66.9±0.3 |
| AWQ | Self-calibration | 80.8±0.3 | 50.0±0.6 | 80.6±0.2 | 58.7±0.1 | 65.1±0.4 | 34.5±0.6 | 79.6±0.3 | 66.1±2.1 | 77.3±0.3 | 73.7±0.3 | 66.6±0.3 |
| GPTQ | C4 | 80.5±0.4 | 48.7±0.8 | 80.5±0.4 | 58.8±0.3 | 65.4±0.7 | 32.7±1.2 | 79.6±0.3 | 71.9±1.4 | 78.1±0.3 | 72.8±1.0 | 66.9±0.3 |
| GPTQ | WikiText | 80.4±0.4 | 48.5±1.0 | 80.4±0.5 | 58.8±0.1 | 65.3±0.2 | 33.2±0.8 | 79.3±0.1 | 69.5±1.6 | 77.7±0.4 | 72.9±0.2 | 66.6±0.3 |
| GPTQ | Vocabulary | 80.0±0.5 | 47.9±1.2 | 80.9±0.6 | 58.0±0.2 | 62.8±0.5 | 33.8±0.4 | 79.2±0.5 | 65.1±1.0 | 76.7±0.3 | 72.6±0.5 | 65.7±0.1 |
| GPTQ | Cosmopedia | 80.8±0.7 | 49.1±0.4 | 81.1±0.7 | 58.9±0.1 | 64.7±0.7 | 34.0±0.9 | 79.2±0.3 | 70.3±1.0 | 77.9±0.4 | 73.4±0.4 | 66.9±0.1 |
| GPTQ | Self-calibration | 79.7±0.5 | 47.4±0.8 | 81.4±0.3 | 58.5±0.3 | 64.9±0.3 | 30.8±0.8 | 79.2±0.3 | 69.5±1.7 | 77.7±0.3 | 72.3±0.4 | 66.1±0.3 |
| SparseGPT | C4 | 63.4±0.9 | 31.0±1.1 | 71.3±1.8 | 43.9±0.4 | 50.9±0.6 | 23.0±1.0 | 70.7±0.6 | 57.4±1.5 | 70.4±0.4 | 65.9±0.5 | 54.8±0.3 |
| SparseGPT | WikiText | 62.1±1.0 | 30.0±1.3 | 66.6±2.2 | 41.4±0.1 | 49.1±1.4 | 22.6±1.3 | 68.3±0.4 | 53.5±0.8 | 68.7±0.5 | 63.9±1.3 | 52.6±0.4 |
| SparseGPT | Vocabulary | 57.0±0.5 | 25.6±1.1 | 65.3±1.4 | 37.2±0.2 | 28.9±1.2 | 20.1±0.7 | 69.2±0.5 | 52.6±0.3 | 61.3±0.5 | 56.1±0.8 | 47.3±0.4 |
| SparseGPT | Cosmopedia | 64.6±1.0 | 31.9±1.1 | 64.8±1.1 | 41.6±0.4 | 34.3±0.9 | 21.8±1.3 | 68.9±0.5 | 53.6±0.5 | 66.4±0.7 | 61.6±1.1 | 50.9±0.3 |
| SparseGPT | Self-calibration | 64.5±0.8 | 32.3±1.0 | 70.7±0.9 | 42.8±0.2 | 43.3±1.5 | 22.0±0.9 | 69.5±0.3 | 58.9±2.4 | 69.6±0.5 | 64.1±0.5 | 53.8±0.4 |
| Wanda | C4 | 57.7±0.6 | 26.8±0.3 | 66.9±1.6 | 38.2±0.1 | 33.9±0.5 | 19.3±0.7 | 68.6±0.2 | 53.5±0.9 | 65.6±0.2 | 59.8±0.4 | 49.0±0.3 |
| Wanda | WikiText | 57.9±0.4 | 28.2±0.5 | 66.9±0.3 | 37.8±0.2 | 34.6±0.4 | 20.4±0.3 | 67.8±0.3 | 53.1±0.3 | 65.2±0.3 | 59.8±0.5 | 49.2±0.1 |
| Wanda | Vocabulary | 53.6±0.4 | 22.9±0.6 | 62.3±0.2 | 34.0±0.1 | 20.0±1.2 | 18.1±0.9 | 66.1±0.5 | 52.1±1.3 | 60.4±0.4 | 57.3±1.1 | 44.7±0.3 |
| Wanda | Cosmopedia | 57.7±0.5 | 26.1±0.2 | 65.7±0.6 | 37.2±0.2 | 26.6±0.4 | 20.0±0.8 | 68.6±0.4 | 52.4±0.7 | 64.0±0.3 | 58.7±0.6 | 47.7±0.2 |
| Wanda | Self-calibration | 58.1±0.4 | 27.5±0.2 | 67.7±0.4 | 37.8±0.2 | 31.8±0.4 | 19.9±0.7 | 69.0±0.4 | 54.3±1.3 | 65.7±0.4 | 59.2±0.5 | 49.1±0.1 |

Per-task observations (mine, from Tables 9-13; the paper discusses only the means):

- Where self-calibration's GPTQ deficit comes from. Mistral 7B: of the -1.0 against WikiText, 44% is RTE (63.0 against 67.5, on 277 examples); the rest is spread over BoolQ -1.4, ARC-c -1.1, LAMBADA -1.1. Llama 3.1 8B: of the -0.8 against C4, RTE (-2.4) and OpenBookQA (-1.9) are 57%; BoolQ goes the other way (+0.9).
- Where its GPTQ gain comes from. Gemma 2B: +1.2 over C4 with all ten tasks non-negative, led by LAMBADA +2.7, WinoGrande +2.0, OpenBookQA +1.8, ARC-c +1.6. This one looks like a real effect.
- What random tokens break under AWQ: BoolQ (-3.6 Phi-2, -3.2 OPT, -2.3 Mistral against C4) and LAMBADA (-2.3, -1.7, -4.2, -1.0, -2.7 across the five models). Under GPTQ on Llama 3.1 8B, 57% of the random-token penalty is RTE (65.1 against 71.9).
- LAMBADA is the most calibration-sensitive task. OPT under Wanda: 22.4 (Vocabulary), 31.0 (Cosmopedia), 40.2 (WikiText), 43.9 (C4), 45.7 (self-calibration), 63.3 uncompressed. Cosmopedia's pruning deficit sits there (Gemma SparseGPT 29.6 against C4 39.7; Llama SparseGPT 34.3 against 50.9).
- Phi-2 under SparseGPT: 78% of self-calibration's +2.1 over C4 is BoolQ (+5.9), RTE (+6.3) and OpenBookQA (+4.4).
- The noise floor is visible. Several quantized cells beat the uncompressed model: OPT AWQ mean 57.6 against 57.4; Gemma AWQ LAMBADA 59.6 against 58.3; Phi-2 AWQ RTE 65.5 against 62.5. RTE moves by -5.2 (Gemma) and +3.0 (Phi-2) under AWQ with C4, and carries a tenth of the mean.
- Task-level balance (added in verification). Over the 200 (model, method, task) cells, self-calibration is above the better of C4 and WikiText in 79, level in 13 and below in 108 (quantization 34, 9, 57; pruning 45, 4, 51). It is strictly the worst of the five sources in 18 cells, 17 of them under AWQ or GPTQ. Under GPTQ on Mistral 7B it is the worst source on six of ten tasks (ARC-e, ARC-c, BoolQ, LAMBADA, PIQA, RTE) and below random tokens on seven (those six and OpenBookQA). Its largest single-task deficits against the best other source are BoolQ under Wanda on Gemma 2B (51.8 against Cosmopedia 62.1, in a cell where it has the best mean) and LAMBADA under SparseGPT on Llama 3.1 8B (43.3 against C4 50.9). Its largest gains are on Phi-2 under pruning (SparseGPT RTE +6.3, BoolQ +5.9, OpenBookQA +4.4; Wanda RTE +5.2).

### Text characteristics of the calibration sets (Table 4, p.8; Table 8, p.16)

PPL = perplexity under the model in the first column (presumably uncompressed; the paper does not say); Rep. = repetitions; Cov. = vocabulary coverage; Div. = n-gram diversity; Zipf = Zipf coefficient. mean±std over the five sets; no std is printed for the Vocabulary PPL.

| Model | Dataset | PPL | Rep. | Cov. | Div. | Zipf |
|---|---|---|---|---|---|---|
| Gemma 2B | C4 | 19.30±1.06 | 0.66±0.01 | 0.10±0.00 | 0.63±0.01 | 1.16±0.01 |
| Gemma 2B | WikiText | 14.93±0.58 | 0.68±0.00 | 0.09±0.00 | 0.65±0.00 | 1.12±0.01 |
| Gemma 2B | Vocabulary | 4.31×10^6 | 0.00±0.00 | 0.64±0.00 | 0.96±0.00 | 0.27±0.00 |
| Gemma 2B | Cosmopedia | 6.49±0.22 | 0.59±0.01 | 0.09±0.00 | 0.65±0.01 | 1.19±0.01 |
| Gemma 2B | Self-calibration | 7.22±0.15 | 0.68±0.00 | 0.07±0.00 | 0.59±0.00 | 1.25±0.01 |
| Llama 3.1 8B | C4 | 8.65±0.50 | 0.64±0.00 | 0.18±0.00 | 0.62±0.01 | 1.16±0.02 |
| Llama 3.1 8B | WikiText | 6.75±0.11 | 0.65±0.00 | 0.16±0.00 | 0.65±0.00 | 1.12±0.01 |
| Llama 3.1 8B | Vocabulary | 7.61×10^5 | 0.01±0.00 | 0.87±0.00 | 0.91±0.00 | 0.49±0.00 |
| Llama 3.1 8B | Cosmopedia | 3.37±0.16 | 0.55±0.02 | 0.18±0.01 | 0.65±0.01 | 1.17±0.01 |
| Llama 3.1 8B | Self-calibration | 6.29±0.09 | 0.66±0.00 | 0.15±0.00 | 0.58±0.00 | 1.24±0.00 |
| Phi-2 2.7B | C4 | 13.01±0.59 | 0.65±0.01 | 0.44±0.01 | 0.63±0.01 | 1.16±0.02 |
| Phi-2 2.7B | WikiText | 10.32±0.10 | 0.65±0.00 | 0.40±0.01 | 0.65±0.00 | 1.12±0.01 |
| Phi-2 2.7B | Vocabulary | 1.98×10^5 | 0.02±0.00 | 0.99±0.00 | 0.87±0.00 | 0.66±0.00 |
| Phi-2 2.7B | Cosmopedia | 4.32±0.08 | 0.59±0.01 | 0.40±0.01 | 0.65±0.00 | 1.16±0.01 |
| Phi-2 2.7B | Self-calibration | 2.41±0.02 | 0.67±0.00 | 0.33±0.00 | 0.57±0.00 | 1.24±0.00 |
| OPT 6.7B | C4 | 11.80±0.46 | 0.65±0.01 | 0.44±0.01 | 0.63±0.01 | 1.16±0.01 |
| OPT 6.7B | WikiText | 11.05±0.16 | 0.65±0.00 | 0.40±0.01 | 0.65±0.00 | 1.12±0.01 |
| OPT 6.7B | Vocabulary | 2.02×10^5 | 0.02±0.00 | 0.99±0.00 | 0.87±0.00 | 0.66±0.00 |
| OPT 6.7B | Cosmopedia | 5.76±0.13 | 0.60±0.01 | 0.40±0.01 | 0.65±0.01 | 1.15±0.01 |
| OPT 6.7B | Self-calibration | 7.06±0.21 | 0.66±0.00 | 0.32±0.01 | 0.57±0.01 | 1.25±0.01 |
| Mistral 7B | C4 | 7.81±0.17 | 0.65±0.01 | 0.47±0.01 | 0.63±0.00 | 1.15±0.01 |
| Mistral 7B | WikiText | 5.81±0.07 | 0.67±0.00 | 0.42±0.01 | 0.65±0.00 | 1.10±0.01 |
| Mistral 7B | Vocabulary | 1.64×10^5 | 0.03±0.00 | 0.98±0.00 | 0.89±0.00 | 0.55±0.00 |
| Mistral 7B | Cosmopedia | 3.07±0.03 | 0.53±0.01 | 0.46±0.00 | 0.67±0.01 | 1.15±0.01 |
| Mistral 7B | Self-calibration | 5.79±0.15 | 0.66±0.00 | 0.41±0.00 | 0.59±0.00 | 1.24±0.00 |

The paper's reading (p.8): self-generated text is coherent, fluent and plausible, and has much lower perplexity than real data; it is less diverse than real text. For Llama 3.1 8B: coverage 0.15 against 0.16-0.18, n-gram diversity 0.58 against 0.62-0.65, Zipf 1.24 against 1.12-1.16, repetitions 0.66 against 0.64-0.65. Footnote 5 says the other models look similar.

Checks and readings (mine):

- The perplexity gap is large for Gemma 2B (7.22 against 14.93 and 19.30), Phi-2 (2.41 against 10.32 and 13.01) and OPT (7.06 against 11.05 and 11.80). It is small for Llama 3.1 8B against WikiText (6.29 against 6.75) and absent for Mistral 7B against WikiText (5.79 against 5.81); against C4 both still show a gap (6.29 against 8.65, 5.79 against 7.81).
- Repetition is not consistently higher: Gemma self-calibration equals WikiText (0.68), and Mistral self-calibration is below WikiText (0.66 against 0.67).
- For a sample drawn at $t = 1$ the expected log-perplexity is the model's own entropy rate, while for real text it is a cross-entropy. So these rows say the models' free-running entropy is at or below their cross-entropy on real text.
- No single statistic tracks calibration quality. Vocabulary has the highest coverage (0.64-0.99) and diversity (0.87-0.96) and is the worst source. Cosmopedia has real-text diversity (0.65-0.67) and the lowest perplexity for four of five models, yet is the worst non-random source in 9 of 10 pruning cells. Self-calibration is the least diverse natural-language source (0.57-0.59) and is the best pruning source in 5 of 10 cells and within 1.0 of the best in the rest. The paper never relates Tables 4 and 8 to Table 2 quantitatively.
- Phi-2's self-calibration perplexity of 2.41 is far below every other text cell, consistent with its samples being templated (next paragraph) and with its synthetic training data (p.4).

Generated samples (Table 3, p.8; Table 7, p.15) show the opening of the first three texts per model at standard sampling. In my words: Gemma 2B gives an encyclopedia-style entry with stray HTML bold tags, a car-dealer advert and a forum post; Llama 3.1 8B a blog page with navigation breadcrumbs, a motivational passage and a news summary; Phi-2 a Python function stub for a maths word problem and two essays under markdown headings; OPT 6.7B forum-style comments and a sports news page; Mistral 7B three blog-style openings. Each begins with the model's BOS token (for Phi-2 that is its end-of-text token).

## Ablations and sensitivity

**Calibration-draw variance (Table 2).** Across five draws of the same source, the std of the ten-task mean is 0.0-0.4 for AWQ, 0.1-0.4 for GPTQ, 0.2-0.8 for SparseGPT and 0.1-0.7 for Wanda. Single tasks move much more: RTE reaches a std of 3.0 under AWQ (Gemma 2B, self-calibration, Table 9), 2.8 under GPTQ (Gemma 2B, C4, Table 9), 5.1 under SparseGPT (Phi-2, WikiText, Table 10) and 3.5 under Wanda (Phi-2, self-calibration, Table 10).

**Number of calibration examples (Sec. 6.1, pp.6-7; Figure 2, p.6).** Subsets of n in {1, 2, 4, 8, 16, 32, 64, 128} examples from each of the five sets, Gemma 2B and Phi-2 only. The figure has eight panels (two models by four methods) with mean curves and shaded std for C4, WikiText, Vocabulary, Cosmopedia and self-calibration (labelled Synthetic in the legend). No values are printed.

- Stated in prose (p.7): pruning Phi-2 with SparseGPT, C4 reaches 54.3 with 128 examples while self-calibration reaches 54.5 with 16. The authors read this as better sample efficiency for pruning. For GPTQ they say the same trend is visible but the margins between sources are too small to conclude.
- Visual impressions from the rendered figure, no numbers implied: the AWQ panels look flat in n, with Vocabulary below the rest; the GPTQ panels rise with n and the self-calibration curve appears to sit on top across the range for Gemma 2B; the SparseGPT panels rise steeply with n, with self-calibration on top at the larger n and Vocabulary at the bottom; the Wanda panels change much less with n than the SparseGPT panels.
- The paper makes no sample-efficiency claim for AWQ and declines one for GPTQ (p.7). The first pass of this note said nothing could be read off for quantization without the underlying values. The values are in the PDF as drawing coordinates and are given next.

**Figure 2 values recovered from the PDF (added in verification; not printed in the paper).** Figure 2 is embedded as a vector drawing, so the eight vertices of each of the 40 mean curves and the edges of each shaded band can be read from the path coordinates and converted to accuracy through the labelled gridlines of each panel. Checks on the recovery: where a panel has more than two labelled gridlines they fall on one straight line with zero residual (the GPTQ and Wanda panels carry no labels and share the axis of the panel to their left, with gridlines at identical heights); the centre of every band equals its mean line; the n = 128 points equal Table 2 to within 0.09 (36 of 40 at one decimal; the four that round differently are AWQ series, see Internal inconsistencies); the n = 128 band half-widths equal Table 2's stds to within 0.07; the two numbers quoted in the prose come out as 54.31 and 54.50. Series colours were assigned from the n = 128 points and agree with the legend. Means are rounded to one decimal.

Gemma 2B, mean ten-task accuracy by number of calibration examples:

| Method | Dataset | n=1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|---|
| AWQ | C4 | 59.4 | 59.7 | 59.7 | 59.5 | 59.3 | 59.1 | 59.5 | 59.4 |
| AWQ | WikiText | 59.5 | 59.4 | 59.4 | 59.5 | 59.4 | 59.5 | 59.4 | 59.4 |
| AWQ | Vocabulary | 59.3 | 59.0 | 59.3 | 59.2 | 59.2 | 59.2 | 59.2 | 59.3 |
| AWQ | Cosmopedia | 59.4 | 59.7 | 59.5 | 60.0 | 59.6 | 59.8 | 59.7 | 59.8 |
| AWQ | Self-calibration | 59.5 | 59.7 | 59.6 | 59.5 | 59.6 | 59.7 | 59.7 | 59.8 |
| GPTQ | C4 | 58.2 | 57.9 | 57.5 | 58.0 | 58.2 | 58.5 | 58.4 | 58.7 |
| GPTQ | WikiText | 57.5 | 57.5 | 57.5 | 57.8 | 57.8 | 58.4 | 58.5 | 58.6 |
| GPTQ | Vocabulary | 56.7 | 57.3 | 57.1 | 57.3 | 57.5 | 57.8 | 57.6 | 57.9 |
| GPTQ | Cosmopedia | 57.2 | 57.6 | 57.5 | 57.7 | 58.2 | 58.5 | 58.6 | 58.5 |
| GPTQ | Self-calibration | 58.4 | 58.8 | 59.1 | 59.0 | 59.3 | 59.6 | 59.5 | 59.9 |
| SparseGPT | C4 | 39.0 | 41.2 | 43.5 | 45.8 | 47.1 | 49.1 | 49.5 | 49.7 |
| SparseGPT | WikiText | 39.1 | 41.8 | 43.8 | 45.1 | 46.7 | 47.3 | 47.7 | 48.3 |
| SparseGPT | Vocabulary | 36.8 | 39.3 | 40.4 | 42.0 | 42.4 | 43.3 | 43.2 | 43.4 |
| SparseGPT | Cosmopedia | 38.3 | 40.7 | 42.7 | 44.6 | 45.2 | 47.1 | 47.5 | 47.7 |
| SparseGPT | Self-calibration | 41.6 | 44.6 | 46.4 | 47.8 | 48.7 | 49.8 | 50.3 | 50.8 |
| Wanda | C4 | 43.4 | 43.3 | 43.9 | 44.3 | 44.5 | 44.3 | 44.4 | 44.2 |
| Wanda | WikiText | 43.2 | 43.9 | 44.0 | 43.8 | 44.1 | 44.5 | 44.6 | 44.8 |
| Wanda | Vocabulary | 41.9 | 41.7 | 41.5 | 42.1 | 42.1 | 42.2 | 42.2 | 42.1 |
| Wanda | Cosmopedia | 43.6 | 43.9 | 44.2 | 44.5 | 44.3 | 44.3 | 44.4 | 44.5 |
| Wanda | Self-calibration | 44.5 | 45.0 | 45.1 | 45.0 | 44.8 | 45.1 | 45.2 | 45.2 |

Phi-2 2.7B, mean ten-task accuracy by number of calibration examples:

| Method | Dataset | n=1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|---|
| AWQ | C4 | 65.1 | 65.2 | 65.2 | 65.3 | 65.3 | 65.3 | 65.3 | 65.4 |
| AWQ | WikiText | 65.1 | 65.0 | 65.2 | 65.3 | 65.4 | 65.4 | 65.4 | 65.4 |
| AWQ | Vocabulary | 64.7 | 64.6 | 64.6 | 64.7 | 64.7 | 64.6 | 64.6 | 64.6 |
| AWQ | Cosmopedia | 65.0 | 65.2 | 65.3 | 65.2 | 65.4 | 65.4 | 65.4 | 65.2 |
| AWQ | Self-calibration | 65.1 | 65.2 | 65.1 | 65.2 | 65.2 | 65.3 | 65.4 | 65.4 |
| GPTQ | C4 | 64.1 | 64.4 | 64.2 | 64.4 | 64.6 | 64.6 | 64.5 | 64.7 |
| GPTQ | WikiText | 63.8 | 64.0 | 64.0 | 64.6 | 64.6 | 64.6 | 64.6 | 64.6 |
| GPTQ | Vocabulary | 64.1 | 64.1 | 64.1 | 64.1 | 64.1 | 64.3 | 64.2 | 64.3 |
| GPTQ | Cosmopedia | 63.8 | 63.8 | 64.0 | 64.1 | 64.3 | 64.3 | 64.2 | 64.3 |
| GPTQ | Self-calibration | 63.8 | 63.7 | 64.1 | 64.6 | 64.7 | 64.9 | 64.8 | 65.0 |
| SparseGPT | C4 | 45.6 | 47.1 | 49.1 | 51.5 | 53.2 | 53.6 | 54.3 | 54.3 |
| SparseGPT | WikiText | 45.5 | 47.3 | 49.3 | 51.0 | 52.1 | 53.0 | 53.1 | 53.3 |
| SparseGPT | Vocabulary | 44.5 | 46.5 | 48.1 | 49.0 | 49.2 | 49.5 | 50.3 | 50.1 |
| SparseGPT | Cosmopedia | 44.7 | 46.2 | 48.5 | 50.3 | 51.0 | 51.6 | 52.2 | 52.3 |
| SparseGPT | Self-calibration | 45.1 | 46.7 | 50.2 | 52.4 | 54.5 | 55.4 | 55.9 | 56.4 |
| Wanda | C4 | 48.8 | 49.4 | 49.7 | 49.4 | 50.0 | 50.3 | 50.3 | 50.4 |
| Wanda | WikiText | 48.1 | 48.7 | 49.1 | 49.3 | 49.7 | 49.8 | 49.5 | 49.9 |
| Wanda | Vocabulary | 46.0 | 47.1 | 47.3 | 47.5 | 47.4 | 47.3 | 47.4 | 47.0 |
| Wanda | Cosmopedia | 48.2 | 49.1 | 48.5 | 49.1 | 49.1 | 49.4 | 49.6 | 49.4 |
| Wanda | Self-calibration | 47.6 | 48.3 | 49.7 | 50.7 | 50.5 | 51.0 | 51.1 | 51.5 |

Readings of the recovered values (mine):

- AWQ at W4 hardly depends on the number of examples. With a single 2,048-token example every text source is within 0.4 of its n = 128 value on both models (largest: Cosmopedia on Gemma 2B, 59.4 to 59.8; C4 on Phi-2, 65.1 to 65.4), and the curves are not monotone in n. Random tokens are the lowest source at every n on Phi-2 (64.6-64.7 against 65.0-65.4 for the text sources) and at seven of eight n on Gemma 2B.
- GPTQ at W4 gains from more examples, but modestly: from n = 1 to n = 128, +0.5 (C4) to +1.5 (self-calibration) on Gemma 2B and +0.1 (Vocabulary) to +1.2 (self-calibration) on Phi-2.
- The GPTQ trend that the paper calls visible but inconclusive (p.7) is in the values. On Gemma 2B self-calibration is the top source at every n, and with two examples (58.8) it is already above C4 with 128 (58.7). On Phi-2 it reaches C4's n = 128 value (64.7) at n = 16. At n = 1 and n = 2 on Phi-2, however, it is at the bottom together with Cosmopedia (63.8 and 63.7, against 64.1 for random tokens), so there is no small-n advantage there.
- SparseGPT gains 5.6 to 11.3 points from n = 1 to n = 128. Self-calibration is the top source at every n on Gemma 2B and from n = 4 on Phi-2 (third at n = 1 and n = 2). It reaches C4's n = 128 value at n = 32 on Gemma 2B and at n = 16 on Phi-2, which is the paper's example. With one example the five sources are within 1.1 of each other on Phi-2 (44.5-45.6), random tokens included.
- Wanda moves by at most 1.8 points over the whole range for every source except self-calibration on Phi-2, which rises from 47.6 to 51.5 and is fourth of five at n = 1 and n = 2.
- Band half-widths (one std over the five sets) stay below 0.9 for the two quantizers at every n. For the pruners they are largest at small n: 2.4 and 2.5 for self-calibration under Wanda on Phi-2 at n = 1 and n = 2, and 1.0-1.4 for nine other series at n = 1.

**Sampling strategy (Sec. 6.2, p.7; Figure 3, p.7).** Grid over $t_{\text{initial}}, t_{\text{final}} \in \{0.0, 0.5, 1.0, 1.5, 2.0\}$ with $n = 10$, Gemma 2B and Phi-2, mean ten-task accuracy over five sets. The cell values are printed in the figure. Rows are $t_{\text{initial}}$, columns $t_{\text{final}}$.

Gemma 2B:

| Method | t_initial | t_final=0.0 | 0.5 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|
| AWQ | 2.0 | 59.8 | 60.1 | 59.5 | 60.1 | 60.1 |
| AWQ | 1.5 | 60.0 | 59.9 | 59.6 | 59.9 | 60.1 |
| AWQ | 1.0 | 59.8 | 60.0 | 59.8 | 60.0 | 60.2 |
| AWQ | 0.5 | 60.3 | 59.9 | 59.7 | 59.9 | 59.8 |
| AWQ | 0.0 | 59.4 | 59.8 | 59.8 | 60.1 | 60.0 |
| GPTQ | 2.0 | 59.0 | 59.3 | 59.5 | 59.6 | 59.5 |
| GPTQ | 1.5 | 59.0 | 59.3 | 59.7 | 59.6 | 59.5 |
| GPTQ | 1.0 | 59.1 | 59.3 | 59.9 | 59.8 | 59.6 |
| GPTQ | 0.5 | 59.0 | 59.0 | 59.6 | 59.9 | 59.6 |
| GPTQ | 0.0 | 58.3 | 59.0 | 59.2 | 59.3 | 59.5 |
| SparseGPT | 2.0 | 47.7 | 49.1 | 50.7 | 50.5 | 50.1 |
| SparseGPT | 1.5 | 47.3 | 48.8 | 51.0 | 50.5 | 50.4 |
| SparseGPT | 1.0 | 47.5 | 48.7 | 50.8 | 50.8 | 50.1 |
| SparseGPT | 0.5 | 46.4 | 48.0 | 50.0 | 50.3 | 49.9 |
| SparseGPT | 0.0 | 42.5 | 45.7 | 48.0 | 49.1 | 49.2 |
| Wanda | 2.0 | 44.5 | 44.6 | 45.3 | 44.9 | 44.7 |
| Wanda | 1.5 | 44.2 | 44.6 | 45.1 | 44.8 | 44.7 |
| Wanda | 1.0 | 44.3 | 44.5 | 45.2 | 45.1 | 44.9 |
| Wanda | 0.5 | 44.2 | 45.1 | 45.1 | 44.7 | 44.5 |
| Wanda | 0.0 | 41.0 | 44.4 | 45.2 | 44.9 | 44.6 |

Phi-2 2.7B:

| Method | t_initial | t_final=0.0 | 0.5 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|
| AWQ | 2.0 | 65.4 | 65.3 | 65.3 | 65.3 | 65.2 |
| AWQ | 1.5 | 65.2 | 65.2 | 65.3 | 65.4 | 65.3 |
| AWQ | 1.0 | 65.2 | 65.2 | 65.4 | 65.3 | 65.3 |
| AWQ | 0.5 | 65.2 | 65.1 | 65.2 | 65.3 | 65.3 |
| AWQ | 0.0 | 64.7 | 65.2 | 65.2 | 65.3 | 65.0 |
| GPTQ | 2.0 | 64.8 | 65.0 | 64.8 | 64.6 | 64.7 |
| GPTQ | 1.5 | 64.7 | 64.8 | 65.0 | 64.7 | 64.7 |
| GPTQ | 1.0 | 64.8 | 64.8 | 65.0 | 64.9 | 64.7 |
| GPTQ | 0.5 | 64.4 | 64.6 | 64.9 | 64.9 | 64.7 |
| GPTQ | 0.0 | 64.3 | 64.6 | 64.9 | 64.7 | 64.6 |
| SparseGPT | 2.0 | 54.5 | 55.0 | 55.6 | 55.9 | 55.5 |
| SparseGPT | 1.5 | 55.1 | 55.7 | 56.2 | 56.1 | 55.7 |
| SparseGPT | 1.0 | 54.8 | 56.0 | 56.4 | 56.5 | 55.5 |
| SparseGPT | 0.5 | 52.4 | 55.0 | 56.3 | 56.3 | 55.4 |
| SparseGPT | 0.0 | 52.1 | 53.9 | 55.4 | 55.5 | 54.8 |
| Wanda | 2.0 | 50.2 | 49.7 | 50.5 | 50.9 | 48.9 |
| Wanda | 1.5 | 50.2 | 50.7 | 51.1 | 51.1 | 49.0 |
| Wanda | 1.0 | 49.7 | 51.0 | 51.5 | 50.5 | 48.7 |
| Wanda | 0.5 | 48.6 | 50.1 | 50.9 | 50.3 | 48.5 |
| Wanda | 0.0 | 44.7 | 49.3 | 50.2 | 50.0 | 48.7 |

Colour-bar ranges printed under the panels: Gemma 2B 59.4-60.3, 58.3-59.9, 42.5-51.0, 41.0-45.3; Phi-2 64.7-65.4, 64.3-65.0, 52.1-56.5, 44.7-51.5 (AWQ, GPTQ, SparseGPT, Wanda).

The paper's reading (p.7): for SparseGPT and Wanda the choice can help a little, for example a higher initial and moderate final temperature on Gemma 2B; low initial and final temperature together is much worse; standard sampling is within 0.5 points of the best cell, so tuning is not essential. From this the authors conclude that generating calibration data from the model itself is a relatively stable and reliable method (p.7). Earlier they say that a careful choice of the two temperatures could improve on the Table 2 numbers (p.5).

Checks and readings (mine):

- The within-0.5 claim holds in all eight panels. Best cell minus standard sampling: Gemma AWQ 0.5, at (0.5, 0.0); Gemma GPTQ 0.0; Gemma SparseGPT 0.2; Gemma Wanda 0.1; Phi-2 AWQ 0.0; Phi-2 GPTQ 0.0; Phi-2 SparseGPT 0.1; Phi-2 Wanda 0.0. For GPTQ on both models standard sampling is already a best cell.
- Greedy decoding is the minimum of every panel. Against standard sampling it loses 0.4 (Gemma AWQ), 1.6 (Gemma GPTQ), 8.3 (Gemma SparseGPT), 4.2 (Gemma Wanda), 0.7 (Phi-2 AWQ), 0.7 (Phi-2 GPTQ), 4.3 (Phi-2 SparseGPT), 6.8 (Phi-2 Wanda).
- Greedy self-generation against random tokens (Table 2, Vocabulary row): worse in three panels (Gemma SparseGPT 42.5 against 43.4; Gemma Wanda 41.0 against 42.1; Phi-2 Wanda 44.7 against 47.0), equal in one (Phi-2 GPTQ 64.3), better in four. For the two quantizers it is never below random tokens (+0.1, +0.4, +0.2, 0.0).
- The AWQ panels have no structure: the Gemma range is 59.4-60.3 and its maximum sits at an arbitrary-looking cell, in line with a std of 0.2-0.4 in Table 2. AWQ is not hurt by $t_{\text{final}} = 2.0$ (Gemma 59.8-60.2 in that column against 59.8 at standard sampling).
- For GPTQ the final temperature matters more than the initial one. The $t_{\text{final}} = 0$ column (ten scheduled tokens, then greedy) is the worst column on Gemma (58.3-59.1 against 59.9); the best cells there have $t_{\text{final}}$ of 1.0 or 1.5. Column means span 0.76 on Gemma 2B against 0.48 for row means. On Phi-2 the same holds only weakly (0.32 against 0.22, about the size of the draw std), and the three best cells, all 65.0, have $t_{\text{final}}$ of 0.5 or 1.0.
- A low-temperature prefix followed by sampling, the cell (0.0, 1.0), is equal to or worse than standard sampling in all eight panels: Gemma 59.8, 59.2, 48.0, 45.2 against 59.8, 59.9, 50.8, 45.2; Phi-2 65.2, 64.9, 55.4, 50.2 against 65.4, 65.0, 56.4, 51.5. That supports the paper's premise that the first tokens set the diversity of what follows. The prefix in that cell is not strictly greedy: with $n = 10$ the temperature climbs linearly from 0 to 1.0 over the first ten steps (0.1, 0.2, ..., 1.0 if $i$ counts from 1), so at most the first token is an argmax.
- A high final temperature hurts the pruners on Phi-2 (added in verification). The $t_{\text{final}} = 2.0$ column is 48.5-49.0 for Wanda against 51.5 at standard sampling, a loss of 2.5-3.0 that is as large as anything in that panel apart from the greedy cell, and 54.8-55.7 for SparseGPT against 56.4. On Gemma 2B the same column costs 0.4-1.6 (SparseGPT) and 0.3-0.7 (Wanda), and for GPTQ it costs 0.3-0.4 on both models. The paper's text mentions only the low-temperature corner.
- The greedy cell against a single sampled example (added in verification; n = 1 points of Figure 2, recovered). Greedy with 128 examples and standard sampling with one example score: Gemma 2B AWQ 59.4 and 59.5, GPTQ 58.3 and 58.4, SparseGPT 42.5 and 41.6, Wanda 41.0 and 44.5; Phi-2 AWQ 64.7 and 65.1, GPTQ 64.3 and 63.8, SparseGPT 52.1 and 45.1, Wanda 44.7 and 47.6. The two agree to within 0.9 in five panels. For SparseGPT on Phi-2 the greedy set is 7.0 better, at the level self-calibration reaches with eight examples (52.4), although all five sources score 44.5-45.6 with one example. For Wanda the greedy set is 3.5 and 2.9 worse than one sampled example. This bears on step 4 under Mathematics and on open question 6.
- Not ablated: the schedule length $n$ (only 10), the first-token stop-word restriction, any model larger than 2.7B, std per cell.

## Limitations

### Stated by the authors

- English only: models, tasks and calibration data. Multilingual models are left to future work; the authors expect the approach to carry over (Limitations, p.9).
- The sample-count ablation covers only Gemma 2B and Phi-2 for compute reasons (footnote 4, p.6). Figure 3 is on the same two models.
- Four compression methods were chosen because not every method can be tested (Sec. 4.3, p.5).
- Self-generated calibration text may be incorrect, biased or harmful; the authors argue this is unlikely to introduce new safety issues, since any such content must already be encoded in the weights (Ethical Considerations, p.9).
- The paper itself hedges two results: self-calibration data may be less diverse than real data (p.8), and for GPTQ the sample-efficiency margins are too small to conclude (p.7).

### Mine

- **One operating point for quantization.** W4, group size 128, weights only. No 3-bit or 2-bit, no activation or KV-cache quantization. The finding that quantization is insensitive to the calibration source is conditional on a regime where compression costs at most 2.0 points, so there is little for any source to change.
- **No data-free reference and no perplexity.** There is no RTN row, so the benefit of having calibration data at all is unknown; the random-token row is the only floor and it is not RTN. No WikiText-2 or C4 perplexity of compressed models is reported, so nothing can be lined up against the tables in the AWQ and GPTQ papers. The evaluation is the opposite of perplexity-only, but that brings its own gap.
- **Claims the tables do not fully support.** See items 5 and 6 under the reading of Table 2: random Vocabulary is not the lowest source in every cell, and against the better of the two real sources the abstract's frequency claim amounts to 8 strict wins in 20, 3 in 10 for quantization, none on the two largest models. Against one real source at a time it is 10 of 20 (C4) and 13 of 20 (WikiText), so the word frequently is defensible on the weaker reading. At task level self-calibration is above the better real source in 79 of 200 cells and below it in 108. The claim of much lower perplexity than real data holds against C4 for all five models (gaps of 2.0 to 12.1) and against WikiText for three; for Llama 3.1 8B and Mistral 7B the gap to WikiText is 0.46 and 0.02 (Tables 4, 8). The paper makes that claim beside Table 4, which shows Gemma 2B and Llama 3.1 8B.
- **Quantization gains and losses cancel.** On the five-model average self-calibration equals C4 for AWQ and GPTQ to within 0.02. The paper's summary that it is at least comparable is fair on average, but under GPTQ on Mistral 7B and Llama 3.1 8B it is 1.0 and 0.8 below the best real source, with five-draw stds of 0.2-0.3, and on Mistral it is nominally below random tokens (65.9 against 66.0).
- **The method's one algorithmic idea is not what Table 2 tests.** The temperature schedule is fixed to 1.0 in the main results. The authors give a reason, a fair comparison between models, and say that tuning the two temperatures could improve the numbers (p.5). What is evaluated is still plain sampling from BOS. The schedule is explored on the two smallest models with one $n$, without std, and the best cell beats standard sampling by at most 0.5.
- **Sample efficiency rests on one quoted pair.** The claim is hedged in the paper and illustrated by SparseGPT on Phi-2 only (p.7). The recovered Figure 2 values support it for SparseGPT on both models from n = 4 and for GPTQ on Gemma 2B. They show the reverse at n = 1 and n = 2 on Phi-2, where self-calibration is last of five under GPTQ, third under SparseGPT and fourth under Wanda.
- **No statistics beyond a five-draw std.** No tests, no confidence intervals. Bold and highlight are decided on means rounded to one decimal, and ties count as matches. Evaluation-set sampling error is not considered; RTE (277 examples) and OpenBookQA (500) carry 20% of the mean and drive several of the differences.
- **Seeds and variance sources.** No seed is stated. The std covers calibration draws only. Whether generation, compression and evaluation are otherwise deterministic is not said.
- **The mechanism is untested.** Representativeness is never measured. There is no comparison of activations, Hessians or AWQ scales between sources. OPT's training data is public (p.4), which would allow a direct test (calibrate OPT on real training text), and the paper does not run it.
- **An external prior does enter.** For three of five models the first token is restricted to an English stop-word list from an external library (p.4). The effect of that restriction is not ablated, so the claim of needing no external data carries a small asterisk.
- **Unmatched implementations.** AWQ and GPTQ come from two different libraries, each with its own hyperparameters, so the AWQ-versus-GPTQ gap in Table 2 is not a controlled method comparison. The source-versus-source comparisons within a method are matched (same count, length, and number of draws).
- **Overhead unreported.** No generation time, no compression time, no GPU-hours. A set costs 262,144 sampled tokens (mine) and the paper never says what that takes.
- **Coverage of methods and models.** Both quantizers are single-pass. No gradient-based or iterative method (OmniQuant, SignRound, AQLM), no rotation-based method, nothing above 8B parameters, no instruction-tuned checkpoint stated.
- **Calibration and test leakage.** I found none of the usual kind: WikiText is a calibration source but there is no WikiText evaluation, and the ten tasks are disjoint from all five sources as far as the paper says. One thing is unchecked: unconditional sampling can regurgitate memorised training text, and nobody verified that generated sets contain no benchmark items.
- **Unspecified data handling.** How 2,048-token examples are cut from C4, WikiText and Cosmopedia documents is not stated; the WikiText variant is not stated; whether concatenated self-generated segments carry several BOS tokens is not stated.

### Internal inconsistencies and loose ends in the PDF

- p.6 says Vocabulary is lowest for every model and method; Tables 2 and 12 show self-calibration lowest for GPTQ on Mistral 7B.
- Ranges and penalties quoted in Sec. 5 differ by 0.1 from those recomputed from the printed means in four places (Gemma ranges 0.6, 7.5, 3.2 against 0.5, 7.4, 3.1; Phi-2 GPTQ penalty 0.5 against 0.4).
- Sec. 6.2 and the Figure 3 caption point to Sec. 3.1 for the sampling parameters; the schedule is defined in Sec. 3.2.
- Sec. 6.3 (p.8) and App. D (p.15) write Gemma 2 where Gemma 2B is meant.
- p.3 gives a start-of-text token as an example BOS; the Llama 3.1 samples in Table 3 show a begin-of-text token.
- Figure 2's legend calls the self-calibration series Synthetic, the word Table 2 uses for a class that also contains Vocabulary and Cosmopedia.
- Figure 2's n = 128 points and Table 2 should describe the same setting. In the recovered values they agree at one decimal in 36 of 40 series. The four exceptions are AWQ series: Gemma 2B C4 59.44 and WikiText 59.43 against 59.5; Phi-2 Vocabulary 64.59 against 64.5 and Cosmopedia 65.21 against 65.3. The AWQ points of the figure may come from separate runs; the paper does not say.
- Sec. 2.1 (p.2) summarises AWQ as keeping a small fraction of weights in higher precision. AWQ's method is per-channel scaling with a uniform integer format; mixed precision is its motivating experiment, not the method (`AWQ.md`).
- Sec. 4.4 says the task list is the union of zero-shot tasks from the four original papers. Per the project notes, the GPTQ paper contributes LAMBADA, PIQA, ARC and StoryCloze, while the AWQ paper's evaluation is perplexity, code, maths and vision-language benchmarks, none of which are among the ten.
- App. E has an unclosed parenthesis after Table 2 (p.15). The reference list prints GPTQ under its OPTQ title (p.10) and lists the Llama 2 paper twice (p.13).

## Relation to other work in this project

- **`AWQ.md`.** AWQ's own robustness evidence is one model at INT3-g128 with two Pile subsets: a domain-mismatch penalty of 0.50-0.60 PPL for AWQ against 2.33-4.89 for GPTQ. This paper gives the same ordering at INT4-g128 with task accuracy on five models: spread across the four text sources 0.1-0.5 for AWQ, 0.1-1.4 for GPTQ. It adds five draws per source and a random-token floor, which shows AWQ is not indifferent to data: random tokens cost 0.2-1.0 against C4. Two caveats on comparability. AWQ here is a library build with a scale step of 0.1, coarser than the 20-point grid in the AWQ paper, and a clip search limited by a parameter called maximum clip tokens (64). And AWQ's default corpus, the Pile, is reported as no longer distributed (p.2). The recovered Figure 2 values add a set-size result at INT4-g128 on two models: with one 2,048-token example AWQ is within 0.4 of its 128-example accuracy for every text source.
- **`GPTQ.md`.** The GPTQ paper fixed the 128 x 2,048-token C4 convention and has no calibration-sensitivity evidence at all. This paper keeps the convention and supplies the missing evidence at W4: std over five draws of 0.1-0.4 on a ten-task mean, a source spread up to 1.4 among text sources, and a sample-count sweep from 1 to 128 (recovered values: +0.5 to +1.5 on Gemma 2B and +0.1 to +1.2 on Phi-2 between one example and 128). The GPTQ variant differs from the original paper: symmetric grid, group size 128, activation ordering, true-sequential, against a per-row asymmetric min-max grid there.
- **`CalibrationOutliers.md`.** That paper concludes that calibration quality barely matters for modern LLMs at W4, with OPT 6.7B the sensitive exception, using nonsense punctuation as the degraded source and bar charts without tables. This paper partly disagrees. Random-vocabulary calibration is the worst or joint-worst source in 19 of 20 cells, including Mistral 7B and Llama 3.1 8B (AWQ -0.6 and -0.9, GPTQ -0.8 and -1.2 against C4), and those gaps are several five-draw stds. OPT 6.7B is not the outlier here under GPTQ (smallest spread, 0.3). The practical message is compatible, though: at W4 the cost of bad calibration data is about one point.
- **`FragCal.md`.** FragCal finds calibration composition matters below 4 bits and for iterative methods (W2 gains of 1.8 pp), with every W4 effect inside ±0.08 pp. This paper never leaves W4 and uses only single-pass quantizers, so it sits in the regime FragCal calls insensitive, yet its GPTQ source effects are larger (up to ±1.0-1.4). The designs differ: replacing the whole source here, adding task documents to a Pile base there; and Gemma 2B and Phi-2 are smaller than FragCal's models. FragCal's motivation cites an earlier paper by two of these authors (Williams and Aletras 2024).
- **`ZipCal.md`.** ZipCal selects calibration text by maximising vocabulary coverage. Tables 4 and 8 here are evidence against coverage as the operative variable: self-generated text has lower coverage and n-gram diversity than C4 or WikiText and matches or beats them in 11 of 20 cells, while the maximum-coverage source (random tokens) is the worst. Both papers agree that at W4 the quantization differences are small relative to draw noise.
- **`LLM-QAT-verified.md`.** The closest precedent for the idea, and not cited here. LLM-QAT trains a quantized student on text generated by the full-precision model: random first token, top-1 for the first three to five tokens, then sampling; about 100k sequences of up to 1,024 tokens; sampled self-generated data beat C4 and WikiText for QAT at W4A6. This paper differs in using BOS-only starts and 128 sequences for PTQ, and its Figure 3 speaks to the recipe: a low-temperature prefix then sampling is never better than plain sampling (cell (0.0, 1.0), where the temperature climbs from 0 to 1.0 over ten tokens), and all-greedy is the worst cell, which agrees in direction with LLM-QAT's own top-1-only row. The settings are not identical: LLM-QAT's prefix is three to five strictly top-1 tokens, and its random first token injects diversity that a BOS-only start lacks.
- **Random-token and self-generated data elsewhere.** `DuQuant.md`: random token ids match WikiText2 at W4A4 because calibration only locates outlier channels. `FPTQ-verified.md`: random tokens roughly match Pile at W8A8 and W4A8. `ZeroQuant.md`: random token ids recover most of the perplexity lost at W4/8 under layer-wise distillation. `BF16Tradeoffs.md`: asserts without numbers that random tokens degrade GPTQ at INT4. `Q-Palette.md`: uses 128K model-generated tokens to estimate layer sensitivities. This paper supplies what those lack: multi-draw accuracy numbers for a random-token source and a model-generated source on AWQ and GPTQ at W4.
- **`TaskStratifiedScaling.md`.** Reports a small calibration-set-size exponent overall that grows at 3 and 2 bits. Figure 2 here varies set size only at 4 bits, where the recovered values give GPTQ at most +1.5 points between one example and 128.
- **`OmniQuant.md`.** Its Table A10 shows in-distribution calibration is always best on its own perplexity test set. This paper cannot be set against that: no perplexity, no activation quantization.
- **`IntactKV.md`, `PrefixQuant.md`.** Both locate massive activations on the initial token. That is relevant to a detail this paper leaves open: self-calibration examples are concatenations of BOS-initiated generations, so they may contain BOS tokens mid-sequence.

## Open questions and research hooks

1. **Go below 4 bits.** Repeat the AWQ and GPTQ rows of Table 2 at W3 and W2 (g128) on the same five models and add one iterative method. FragCal predicts source effects grow at W2 for iterative methods. Specific test: does self-calibration's GPTQ deficit on Mistral 7B and Llama 3.1 8B (-1.0, -0.8 at W4) widen, and does its gain on Gemma 2B (+1.2) persist?
2. **Test the hypothesis where it can be tested.** OPT is the one model with public training data (p.4). Calibrate OPT-6.7B on real training text. If representativeness is what matters, training text should be at least as good as self-generated text, and both at least as good as C4. The paper's own argument goes further: it says sampled training examples can be noisy (p.3), which would let self-generated text beat them. The experiment separates the two readings. As it stands OPT is the model where self-calibration changes nothing (-0.1 to +0.1 under all four methods).
3. **Measure the statistics, not only accuracy.** Per layer, compare $H = XX^\top$ and AWQ's $\mathbf s_X$ from each source against a large-sample reference (relative Frobenius distance, top-eigenvector cosine, as in FragCal's Hessian spot check). Does distance to the reference predict the accuracy ordering, and does it differ between the small and large models?
4. **Explain the model-ordered sign pattern.** Self-calibration minus the best real source is non-negative for Gemma 2B and Phi-2, about zero for OPT, negative for Mistral 7B and Llama 3.1 8B, under all four methods. Candidates: real web text is off-distribution for Phi-2's synthetic training data but on-distribution for Mistral and Llama; lower token coverage of self-generated text hurts more with larger models; segment structure (how many generations are concatenated per example). The stop-word restriction cannot be the cause, since it applies to Gemma as well. Log segments per example and vary the first-token rule.
5. **BOS inside calibration examples.** If concatenated generations keep their BOS tokens, test whether mid-sequence BOS positions produce outlier activations that distort $H$ or $\mathbf s_X$, by masking them from the statistics. IntactKV and PrefixQuant suggest the initial token is special.
6. **Is greedy collapse just n = 1?** If greedy from BOS yields one sequence, its score should be close to standard sampling with a single example (the leftmost points of Figure 2). If it is, the damage is purely the loss of across-example diversity, which says how much of calibration quality is sample diversity. With the recovered Figure 2 points this can be checked in part (see Sampling strategy): the two agree within 0.9 for AWQ and GPTQ on both models and for SparseGPT on Gemma 2B, but the greedy set is 7.0 better for SparseGPT on Phi-2 and about 3 worse for Wanda on both models. So greedy collapse is not simply n = 1. Still open: how many distinct sequences a greedy set contains for each model (count them in the output of the released code), and why Wanda does worse on greedy text than on one sampled example.
7. **Temperature and mixtures for the larger models.** Figure 3 covers only the two models where $t = 1$ already wins. On Mistral and Llama, does $t_{\text{final}} = 1.5$, a different $n$, or a half-real half-self set close the GPTQ gap?
8. **Predict calibration quality from text statistics.** Tables 2, 4 and 8 give 25 (model, source) points per method. Fit accuracy loss on PPL, Rep., Cov., Div. and Zipf. The qualitative reading above is that no single statistic works; a fit would say what a selector such as ZipCal should optimise.
9. **Activation and KV-cache quantization.** Static activation ranges are set by the calibration set. Self-generated text covers fewer tokens and may under-sample rare-token outliers. Test W4A8 and W4A4 with self-calibration against C4.
10. **Add the reference points.** RTN at W4-g128 on the same harness and WikiText-2/C4 perplexity for every quantized model, so the size of the source effect can be compared with the size of the benefit of calibrating at all.
11. **Chat models.** Compare BOS-only sampling from an instruction-tuned model with sampling through its chat template, scoring on instruction-following tasks.
12. **Self-calibration from the compressed model.** Generate from the partially or fully quantized model and recalibrate. Does on-policy data for the quantized model help or compound its errors?

## Reproducibility

- **Code**: https://github.com/mlsw/llm-compression-calibration (p.1). Not inspected for this note.
- **Software (App. A, p.15)**: Hugging Face Transformers and Datasets; NVIDIA TensorRT Model Optimizer (AWQ); AutoGPTQ (GPTQ); the Wanda authors' implementation (SparseGPT, Wanda); EleutherAI evaluation harness. No versions are given. Library pages as printed in footnote 6 (p.15): https://nvidia.github.io/TensorRT-Model-Optimizer and https://github.com/AutoGPTQ/AutoGPTQ.
- **Hardware (p.15)**: one NVIDIA A100 80GB. No runtime, GPU-hours or memory figures anywhere.
- **Hyperparameters**: Table 6, reproduced under Experimental setup. [FROM MEMORY] In the libraries these correspond to AutoGPTQ's damping percentage, activation-order and true-sequential flags, and to the Model Optimizer's AWQ scale step, clip shrink step, minimum clip ratio and maximum tokens per batch.
- **Calibration**: 128 examples x 2,048 tokens; five sets per source (p.4). Self-calibration at $t_{\text{initial}} = t_{\text{final}} = 1.0$ for all main results (p.5); the grid $\{0, 0.5, 1, 1.5, 2\}^2$ with $n = 10$ for Figure 3 (p.7); subset sizes 1 to 128 for Figure 2 (p.6).
- **Seeds**: none stated. Variation is reported over the five calibration sets only.
- **Evaluation**: ten zero-shot tasks through the harness, split and example counts per Table 5 (p.15). The accuracy variant per task (plain or length-normalised) is not stated.
- **What a re-implementation has to guess**: exact checkpoints and revisions (only family and size are named; Mistral is v0.3); base or instruction-tuned; WikiText variant and split; C4 shard; Cosmopedia subset; how 2,048-token windows are cut from documents; BOS and EOS handling when generations are concatenated; whether examples are generated one by one or cut from a stream; how the stop-word restriction is applied; schedule indexing; whether embeddings and the LM head are quantized; AWQ grid symmetry; all seeds.

## Verification log

Independent check of this note against the paper, made after the note was written by a reader who did not write it. Sources: the page-marked text, the seven rendered PDF chunks (all 19 pages viewed, including both formulas on p.4, both on p.8, Tables 1-13 and Figures 1-3), and the original PDF for font names, fill rectangles and drawing paths. No web source was used.

### Claims checked

About 2,280, all of the note; nothing was sampled. Copied cells are counted one by one. For prose the count is a tally of distinct checkable statements. A correction that touches two sections is counted in both.

| Group | Count | Result |
|---|---|---|
| Copied table and figure cells: Table 2 (105), Tables 9-13 (1,155), Tables 4 and 8 (125), Figure 3 (200) | 1,585 | all match the text layer; the numeric tokens of those pages also match a separate pypdf extraction of the original PDF |
| Other copied entries: Table 1 marks (18), Table 5 counts (10), Table 6 rows (17), Figure 3 colour-bar ends (16), bold and highlight marks of Table 2 (20) | 81 | all match; bold confirmed from font names (11 cells), highlight from fill rectangles (17 cells) |
| Header and read coverage | 30 | 2 corrected |
| Core problem | 17 | 1 corrected |
| Mathematics: four display formulas, special cases, [mine] derivations, sanity table | 82 | the four formulas match symbol by symbol; 4 corrected, softened or tagged |
| Algorithm and cost | 24 | all confirmed |
| Experimental setup (apart from Tables 5 and 6) | 44 | 2 corrected |
| Readings of Table 2, derived summaries, per-task observations | 182 | all arithmetic reproduced by script; 3 corrected or qualified |
| Text characteristics and samples | 31 | all confirmed |
| Ablations: draw variance, Figure 2, Figure 3 | 72 | 3 corrected |
| Limitations and internal inconsistencies | 45 | 3 corrected or softened |
| Relation to other work | 49 | statements about this paper confirmed; statements about other papers match the project notes cited; 1 corrected |
| Open questions and reproducibility | 37 | 2 corrected |
| Total | 2,279 | 18 corrections |

No error was found in any copied table or figure cell, in the four display formulas, in the hyperparameter table, in the author and affiliation list, in any page, table or figure reference, or in the [mine] arithmetic apart from correction 10. The note's checks (b), (c) and (d) under Read coverage were reproduced: the largest gap between a printed Mean and the average of its ten tasks is 0.06; Table 2 equals the Mean columns of Tables 9-13, stds included; every Figure 3 panel's extremes equal its colour bar and its (1.0, 1.0) cell equals Table 2.

### Corrections

| # | Location in the note | The note said | The paper says | Page |
|---|---|---|---|---|
| 1 | Read coverage; Ablations, Figure 2 | Figure 2's values are "not recoverable", and nothing can be read off for quantization "without the underlying values" | The values are not printed, but Figure 2 is a vector drawing inside the PDF. All 40 mean curves and their bands were read from the path coordinates and validated against Table 2 and the two numbers in the prose. | p.6, p.7 |
| 2 | Header, relevance | Pruning "is where the method's gains are" | The larger gains are in pruning, but GPTQ on Gemma 2B gains 1.2 over C4 (59.9±0.3 against 58.7±0.4). | p.5 |
| 3 | Core problem, last paragraph | The accuracy edge "holds for pruning and is mixed for quantization" | Against the other synthetic sources it holds in 10 of 10 pruning cells and 7 of 10 quantization cells. Against the better real source pruning is 5 wins and 5 losses, quantization 3 wins, 3 ties, 4 losses. | p.5 |
| 4 | Mathematics, step 4; open question 6 | Greedy cells "would" be one sequence repeated, with no evidence either way | Not discussed in the text. The figures fit it for Gemma 2B (greedy GPTQ 58.3 and SparseGPT 42.5 against 58.4 and 41.6 with one example) and not for SparseGPT on Phi-2 (52.1 against 45.1). Softened to a possibility. | p.6, p.7 |
| 5 | Mathematics, where the calibration set enters | AWQ "is the less source-sensitive of the two in Table 2" | True among the four text sources. Random tokens cost AWQ 0.72 and GPTQ 0.68 on the five-model average against C4, and cost AWQ more on Phi-2 (0.9 against 0.4) and OPT 6.7B (1.0 against 0.2). | p.5 |
| 6 | Mathematics, text metrics; caption of the text-characteristics table | Perplexity "under the uncompressed model" | The paper says the perplexity is computed for a given model and does not say in which state. Now marked as a presumption. | pp.7-8 |
| 7 | Mathematics, sanity table | "about 770 control tokens" for Mistral 7B v0.3, untagged | Not in the paper. Now tagged [FROM MEMORY]. | none |
| 8 | Experimental setup, models | Phi-2's training data "is largely synthetic text from GPT-3.5" | A substantial proportion is synthetic. The training data of all models is reported to include public web documents. | p.4 |
| 9 | Experimental setup, scale | "Each figure overlaps Table 2 at one setting", without limit | Exact for Figure 3 (all eight (1.0, 1.0) cells). For Figure 2, 36 of 40 points at n = 128 agree at one decimal; four AWQ points differ by 0.06-0.09. | p.5, p.6, p.7 |
| 10 | What these say, GPTQ bullet | "-1.0 and -0.8 on Mistral 7B and Llama 3.1 8B" in a comparison with C4 | Against C4 the gaps are -0.9 (65.9 against 66.8) and -0.8 (66.1 against 66.9). The -1.0 is against WikiText (66.9). | p.5 |
| 11 | Reading of Table 2, item 3 | "Confirmed" that self-calibration does not beat real data on Mistral 7B and Llama 3.1 8B, without limit | True against the better real source. In the four pruning cells self-calibration is above one of the two real sources: WikiText in three, C4 in one. | p.5 |
| 12 | Reading of Table 2, item 6; Limitations, unsupported claims | The abstract's frequency claim reduced to 8 strict wins in 20 and none on the two largest models | That is the count against the better of C4 and WikiText. Against C4 alone it is 10 wins, 2 ties, 8 losses; against WikiText alone 13, 2, 5. The abstract does not say which comparison it means. | p.1, p.5 |
| 13 | Ablations, Figure 3, GPTQ bullet | "the best cells have t_final of 1.0 or 1.5" | True for Gemma 2B (59.9 at (1.0, 1.0) and (0.5, 1.5)). On Phi-2 the three best cells (65.0) have t_final of 0.5 or 1.0. | p.7 |
| 14 | Ablations, Figure 3; Relation to other work, LLM-QAT | Cell (0.0, 1.0) called "a greedy-first prefix followed by sampling" | With n = 10 the temperature rises linearly from 0 to 1.0 over the first ten steps, so at most the first token is an argmax. | p.4, p.7 |
| 15 | Limitations, stated by the authors | Problematic self-generated text "cannot introduce safety problems that are not already in the weights" | The paper says it is unlikely to introduce new safety issues. | p.9 |
| 16 | Limitations, unsupported claims | Lower perplexity than real data "holds for three of five models" | Against C4 it holds for all five (gaps of 2.0 to 12.1). Against WikiText it holds for three. The claim is made beside Table 4, which shows Gemma 2B and Llama 3.1 8B. | p.8, p.16 |
| 17 | Limitations, the method's one idea | Temperature fixed at 1.0 in Table 2, given without the authors' reason | The paper says the choice is for a fair comparison between models and that careful selection could bring further improvement. | p.5 |
| 18 | Open question 2 | "The hypothesis predicts training text at least as good as self-generated text" | The paper also argues that single training examples can be noisy and unrepresentative, so its hypothesis allows self-generated text to do better than sampled training text. | p.3 |

### Added

1. Recovered values of Figure 2: two tables (40 series of eight points), the checks on the recovery, and six readings. AWQ is within 0.4 of its 128-example accuracy with one example; GPTQ gains 0.1 to 1.5 points between one example and 128; self-calibration has no advantage at n = 1 and n = 2 on Phi-2.
2. Core problem: the authors' novelty claim and their argument that even real training examples can be noisy (both p.3).
3. Core problem: the Table 1 caption and the two reasons given for withheld training data (p.2).
4. Algorithm: Figure 1 described; two more points the paper leaves unspecified.
5. Experimental setup: the training data of all five models is reported to include public web documents (p.4).
6. Reading of Table 2: the paper presents the low sensitivity of quantization as corroborating Williams and Aletras 2024 (p.6).
7. Reading of Table 2: win, tie and loss counts against each real source separately; the pruning cells of the two largest models lie between the two real sources.
8. Per-task observations: task-level balance over the 200 cells (79 above the better real source, 13 level, 108 below); the 18 cells where self-calibration is the worst of five sources; its largest single-task deficits and gains.
9. Significance bullet: 0.45 is the evaluation error of one mean; the sources are compared on the same test items.
10. Text characteristics: the C4 perplexity gaps for Llama 3.1 8B and Mistral 7B.
11. Draw variance: Wanda's largest RTE std (3.5).
12. Figure 3: the authors' conclusion (p.7) and their remark that tuning could help (p.5); row and column mean spans for GPTQ; the cost of the t_final = 2.0 column for the pruners on Phi-2.
13. Figure 3 against Figure 2: the greedy cell against the one-example point in all eight panels.
14. Limitations: the sample-efficiency claim rests on one quoted pair, with what the recovered values add.
15. Internal inconsistencies: four AWQ end points of Figure 2 that differ from Table 2.
16. Relation to other work: recovered set-size numbers in the AWQ, GPTQ and TaskStratifiedScaling entries.
17. Reproducibility: the two library addresses of footnote 6; one more item a re-implementation has to guess.

### Not verified

- The [FROM MEMORY] items: the venue (NAACL 2025), the vocabulary sizes and the Mistral control-token count in the sanity table, SparseGPT's use of the same Hessian as GPTQ, and the library parameter names under Reproducibility. None is in the PDF and no web source was consulted. None contradicts the paper; the vocabulary sizes reproduce the printed coverage and repetition of the random baseline.
- Statements about other papers. They were compared with this project's notes (AWQ, GPTQ, ZipCal, CalibrationOutliers, FragCal, LLM-QAT-verified, DuQuant, FPTQ-verified, ZeroQuant, BF16Tradeoffs, Q-Palette, TaskStratifiedScaling, OmniQuant, IntactKV, PrefixQuant), and each statement checked was found there. The other PDFs were not opened.
- The released code was not opened. So three things stay open: whether a greedy set is one sequence or several; whether the stop-word step is applied to every concatenated generation; and why four AWQ end points of Figure 2 differ from Table 2.
- Recovered Figure 2 values. They come from drawing coordinates, not printed numbers. Everything with a printed counterpart is reproduced: the 40 end points to within 0.09, their 40 stds to within 0.07, and both numbers quoted on p.7. The remaining interior points rest on the same linear maps.
- The first pass's statement that it used a layout-mode extraction could not be checked as a process. The numbers it concerns were confirmed by a separate extraction.
- The note's own estimates (Welch-style t values, an evaluation error of about 0.45 points) were reproduced as arithmetic. Their assumptions, such as independent tasks and the printed std taken as a sample std, were not tested.

### Ledger

`ptq/research_notes/ledger/SelfCalibration.csv` was present, well formed (eight columns, as in `AWQ.csv`) and in agreement with the read coverage: 19 pages; pp.1-9 and 15-19 read in full; references skimmed; Appendices A-E. Two fields were updated to record the verification pass and the fact that the Figure 2 values, though not printed, have been recovered.
