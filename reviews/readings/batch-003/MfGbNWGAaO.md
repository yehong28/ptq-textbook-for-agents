# QUENCH: Prune Iteratively and Quantise Once for Training-Free LLM Compression
Coverage | Paper: archived extracted text pp. 1–15 of 15 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 6 author responses, 3 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=MfGbNWGAaO) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=MfGbNWGAaO&noteId=TutsxxyqCK)

## Which errors should a correction spend its rank on?

[§§3–4, pp. 3–5](https://openreview.net/pdf?id=MfGbNWGAaO#page=3) pose a useful ordering question. Once a second branch will restore part of a compressed layer, the sparse branch can focus on what the correction leaves uncovered. At each round SparseGPT prunes the original weights minus the previous low-rank correction to two survivors per four. EoRA then fits the residual of the **original** weights against that new sparse matrix. The fit replaces the previous factors at fixed rank. Recomputing activations through modified blocks and using an approximate pruner preclude a descent argument for one fixed objective.

After the last pruning pass, per-row Lloyd clustering quantizes just the survivors. The final correction targets total error including rounding. [Appendix A–B, p. 13](https://openreview.net/pdf?id=MfGbNWGAaO#page=13) derives the solution as truncated SVD in coordinates weighted by the calibration input second moment, mapped back afterward. The derivation needs positive definiteness. The implementation leaves exact zero eigenvalues and its accumulation discounts earlier sequences. These details matter when comparing task-specific corrections.

## Two interactions the manuscript actually tests

[Figure 2 and Table 4, p. 8](https://openreview.net/pdf?id=MfGbNWGAaO#page=8) compare equal final representations on Llama-3-8B. At one round the preliminary correction in the delayed schedule gets discarded, so both routes coincide at perplexity 13.14. At five rounds repeated quantization reaches 16.98 and delaying it reaches 12.01. Offline work differs by four quantizations and one correction in opposite directions. That leaves a residual confound in attributing the loss to changing codebooks.

[Table 2 and Figure 3](https://openreview.net/pdf?id=MfGbNWGAaO#page=7) concern **dense** three-bit compression. Weighting centroid updates by input-channel second moments raises uncorrected ARC-Challenge from 29.52% to 41.81%. With rank-128 EoRA the same comparison goes from 47.44% to 46.84%. The unweighted three-seed mean is itself 46.84% in [Table 9](https://openreview.net/pdf?id=MfGbNWGAaO#page=15). This is evidence of overlapping work. It does not establish that all importance measures become redundant. Learned level placement still beats corrected rowwise uniform rounding by 16.98 points in the single-seed grid.

## How the rebuttal changed the claim

The [general reply](https://openreview.net/forum?id=MfGbNWGAaO&noteId=AWqD3DQP9u) concedes that the iterative stage belongs to the HASSLE-free/3BASiL family and that the plain codebook is a special case of earlier work. The three-seed recalibration comparison gives 12.09 ± 0.13 versus 16.74 ± 0.19 perplexity for late versus repeated quantization. On HASSLE-free at 80 iterations the difference shrinks to 11.31 versus 11.44. Its size depends on the first stage.

* [F2vq](https://openreview.net/forum?id=MfGbNWGAaO&noteId=5cAtPBbEBO) asks which gains require moving the support, whether calibration changes the sparse base and why keep sparsity at similar storage. The [fixed-mask reply](https://openreview.net/forum?id=MfGbNWGAaO&noteId=NneD96ZanF) reports pre-quantization perplexities of 10.91 after one round, 10.47 after five with the mask fixed and 9.92 after five with updates. This attributes about 56% of the observed improvement to allowing reselection under this control. Original task-specific fits affected support from round two onward. A single mixed calibration checkpoint now gives 12.61 perplexity and 33.62 ARC-C. Three-bit sparse cost reaches 3.29 bits per original weight including one metadata bit, versus 3.41 for dense rank-64 EBQ with much lower perplexity of 7.42. The [reviewer maintains the score](https://openreview.net/forum?id=MfGbNWGAaO&noteId=IfUDAmvW3J) after the correction.
* [ivHt](https://openreview.net/forum?id=MfGbNWGAaO&noteId=X0s4BliEm4) asks for full pipelines at common rank and calibration, LeanQuant, scale and deployment. [Matched experiments](https://openreview.net/forum?id=MfGbNWGAaO&noteId=V63m5a5wjX) shrink LeanQuant's dense perplexity advantage from 15.10 to 0.11 with a rank-64 correction. On Qwen3-8B only the stronger 3BASiL first stage beats sparse four-bit EoRA on all four metrics. Five rounds cost 3.9 hours against 1.2 for one round. The [follow-up](https://openreview.net/forum?id=MfGbNWGAaO&noteId=h8NIf1FNOz) distinguishes 16-bit sparse inference from the projected packed format. The [authors confirm](https://openreview.net/forum?id=MfGbNWGAaO&noteId=o4OfoB1u5E) 4.98 GB is computed. Measured weight memory falls from 15.1 to 10.0 GiB while batch-one latency rises from 24.7 to 36.8 ms/token. A bandwidth estimate and planned larger run leave both concerns open.
* [4jCk](https://openreview.net/forum?id=MfGbNWGAaO&noteId=obD1DJmFw2) asks about stronger reasoning tests, ProjQ, OBR, low bits, pruner choice and cost. The [reply](https://openreview.net/forum?id=MfGbNWGAaO&noteId=jp6a0BpE0W) reports iteration helps Wanda and magnitude pruning too, with SparseGPT ahead. The stronger stage drops to 19.37 ARC-C at two bits. Long-generation tests and direct ProjQ/OBR comparisons remain absent. [4jCk raises the score](https://openreview.net/forum?id=MfGbNWGAaO&noteId=bhHx1UD60V) and the [authors revise framing](https://openreview.net/forum?id=MfGbNWGAaO&noteId=PcwLI5uliF).

## Textbook consequence

The [chair](https://openreview.net/forum?id=MfGbNWGAaO&noteId=Il75npjM8c) accepts the scheduling evidence within sparse compression. A decisive next test freezes masks and codebooks independently, matches correction opportunities and measures how much of last round's weighted residual subspace survives. Distinguish a schedule recommendation conditional on a required sparse format from a claim that sparsity wins the storage frontier.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [4jCk](https://openreview.net/forum?id=MfGbNWGAaO&noteId=obD1DJmFw2) | 60 | substantive | Changes emphasis to presenting the main finding after the pruner and reasoning results. Limited independent checking visible. |
| [ivHt](https://openreview.net/forum?id=MfGbNWGAaO&noteId=X0s4BliEm4) | 70 | substantive | Requests matched rank and calibration across complete pipelines and weighs the narrowed gap against remaining deployment concerns. |
| [F2vq](https://openreview.net/forum?id=MfGbNWGAaO&noteId=5cAtPBbEBO) | 70 | substantive | Separates support changes from calibration of the sparse base and keeps the equal-storage dense alternative open after the reply. |

<!-- checked pages=1-15 reviews=all discussion=all -->
