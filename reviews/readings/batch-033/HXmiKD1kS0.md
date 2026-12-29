# RC-VQ — Recovering What Calibration Discards with Vector-Quantized Residual Correction

Coverage | Paper: pp. 1–15 of 15 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 0 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=HXmiKD1kS0#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=HXmiKD1kS0) · [Chair](https://openreview.net/forum?id=HXmiKD1kS0&noteId=13ag5ruoCp) · [Reject](https://openreview.net/forum?id=HXmiKD1kS0&noteId=6RW01pCUCa)

## What does residual structure tell us to buy?

The authors ask whether calibration leaves useful information in a compressor’s discarded weights. RC-VQ fits a codebook to the difference between the original and reconstructed MLP projection, with separate experiments on activation-aware SVD, AWQ and quantized factors (pp. 3–4). The corrector uses weights alone. The base still uses 128 WikiText-2 samples (p. 6). PolarVQ clusters short vectors by direction, then refines each group by squared error with magnitude stored in the codewords.

On Qwen3.5 4B an extra 3.01 bits per compressed weight lowers WikiText-2 perplexity from 9.735 to 9.591 ± 0.029 against FP16 at 9.585 (pp. 7, 14, Table 4). That closes 96% of a 0.150 gap. Rank 377 at the same storage reaches 9.677, while scalar residual rounding at 3.13 bits reaches 9.619. On the stacked LLaMA-3 base, purely directional clustering reaches 13.179 against 7.871 for PolarVQ and 7.829 for Euclidean clustering (Table 2, p. 9). The empirical case for a robust objective is stronger than the claimed universal spectral explanation.

## Three ways to challenge the inference

[P3cU](https://openreview.net/forum?id=HXmiKD1kS0&noteId=FKRNQWtcsI) identifies two mathematical problems on p. 5. A perfectly flat spectrum with d nonzero singular values permits a rank-r approximation retaining r/d of its squared energy, even without isolated spikes. A good bulk fit cannot bound captured energy by above-edge energy or establish independent entries. Exact truncation also creates zero singular values. A positive geometric mean needs an explicit convention. The reviewer seeks calibration changes, recent structural and quantization baselines, complete appendices and stronger novelty evidence. One seed and close subtask averages on VisualWebBench (pp. 8, 13) cannot establish per-answer restoration.

[TVrr](https://openreview.net/forum?id=HXmiKD1kS0&noteId=uRr9D173vE) takes the argument further. Weight-space flatness can coexist with concentrated error on the inputs that matter. Compare cumulative singular energy before and after weighting by the activation covariance, then fit the corresponding low-rank control. Lower bit widths and methods deliberately shaping the residual could change that ordering. These remain open tests.

[yfsU](https://openreview.net/forum?id=HXmiKD1kS0&noteId=k7DubH0mMc) separates fitting a weight residual from learning a task correction. The reported low-rank comparison cannot settle what trained LoRA could recover. More immediately, a 4-bit base plus 3-bit correction competes with a higher-precision base. Attention and embeddings stay untouched. The hybrid path cuts decode memory from 33.7 to 23.1 GiB but slows generation from 74.5 to 24.4 tokens/s (Appendix G, p. 13). A proposed fused kernel lacks measured results.

## Which comparison survives?

[P3cU’s follow-up](https://openreview.net/forum?id=HXmiKD1kS0&noteId=Ibv8jBG4ve) credits corrections yet maintains the rating. The reviewer and [chair](https://openreview.net/forum?id=HXmiKD1kS0&noteId=13ag5ruoCp) report that at matched total storage higher-precision AWQ matches or beats the composite method in several settings before [rejection](https://openreview.net/forum?id=HXmiKD1kS0&noteId=6RW01pCUCa). Their account of revised Table 7 is secondhand here. The archive lacks the author replies and revised table. The submitted extraction has bare C–F headings followed by Tables 4–6 and Figure 4, and refers separate visual and commonsense scores to supplementary material. Authors disclose AI support for writing, retrieval, research discussions, scripts and result checking (p. 10).

Retain the narrower finding for a fixed legacy base. When deployment permits changing that base, compare spending the entire budget anew.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [yfsU](https://openreview.net/forum?id=HXmiKD1kS0&noteId=k7DubH0mMc) | 60 | substantive | Separates task training from fitting weight residuals and calls for total-rate controls. The review assumes throughput properties of INT8 that this submission does not test. |
| [P3cU](https://openreview.net/forum?id=HXmiKD1kS0&noteId=FKRNQWtcsI) | 80 | substantive | Supplies a flat-spectrum counterexample, checks the geometric mean and reassesses the added matched-rate comparison. The later memory criticism needs qualification given submitted Appendix G. |
| [TVrr](https://openreview.net/forum?id=HXmiKD1kS0&noteId=uRr9D173vE) | 70 | substantive | Connects the invalid spike bound to an activation-weighted alternative and proposes quantizers that change residual structure. The proposed reranking remains untested here. |

<!-- checked pages=1-15 reviews=all discussion=all -->
