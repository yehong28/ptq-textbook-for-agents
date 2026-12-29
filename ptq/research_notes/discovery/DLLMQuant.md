# DLLMQuant: Quantizing Diffusion-based Large Language Models

[Primary paper, 2508.14090v2](https://arxiv.org/html/2508.14090v2). Certainty-guided method, Eq. 10, experimental setup, results and Tables 1–6 in HTML. Cross-checked PDF text on pp. 6–7.

## A difference between the review summary and the paper

The saved review notes, §7 (workspace file `ptq/rejected_papers/00-quick-review-summaries.md`) flag missing timing. The [v2 paper, pp. 6–7](https://arxiv.org/pdf/2508.14090v2#page=6) includes throughput, memory and ablations. Check which version each reviewer saw before interpreting this discrepancy.

The setup reports symmetric per-channel weights, asymmetric per-token activations, 128 WinoGrande calibration segments and A6000 GPUs by default. Table 1’s LLaDA-8B W4A4 nine-task average rises from 51.03 with QuaRot to 54.29 with DLLMQuant++. Table 5 labels the matching baseline GPTQ. The setup uses GPTQ inside QuaRot. Do not count the rows twice. Eq. 10 weights tokens by mask state and confidence before forming the activation Gram matrix.

## Two arithmetic checks

- [Table 4](https://arxiv.org/pdf/2508.14090v2#page=7) reports 34.59 and 50.14 tokens/s for LLaDA, giving **1.45×** by division. Its speedup column says 1.71×. Derived ratios across all three rows average 1.56×. Raw timings would resolve which entry is wrong.
- The nine displayed scores in the LLaDA full-precision row of Table 1 average **58.99**, compared with the printed 59.87. This exceeds ordinary rounding error.

The [ICML 2026 publication](https://proceedings.mlr.press/v306/xu26h.html) uses a revised title and adds Zhixuan Chen to the two-person preprint byline. The [separate review audit](../reviews/DLLMQuant.md) checked both discrepancies in the proceedings PDF. Treat these as two versions of one work.

## Proposed check

Hold the diffusion schedule, output length, mask RNG and WinoGrande split fixed. Cross sampling strategy with confidence weighting and verify that the AWQ branch invokes the claimed compensation stage. Report wall time per completed answer and per denoising pass. The claimed gain would narrow if it requires more decoding steps or disappears on a disjoint calibration set.

**Remaining checks** — Full derivations, visual plots, submitted review version, released code and timing environment beyond paper defaults.
