# MoE-VQ: A Model-Agnostic Gaussian Vector Codebook for 2-Bit Expert Weight Quantization
Coverage | Paper: archived extracted text pp. 1–31 of 31 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=f92skggSl2) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=f92skggSl2&noteId=LGAF5G8AJD)

## Can one table serve every expert?

The PDF running header says published. The [program decision](https://openreview.net/forum?id=f92skggSl2&noteId=LGAF5G8AJD) is rejection. The scientific question is whether a shared synthetic codebook can dispense with both model-specific fitting and online rotation. [Sections 2–3](https://openreview.net/pdf?id=f92skggSl2#page=3) find similar pooled marginals after dividing row groups of 128 by RMS. [Appendix E](https://openreview.net/pdf?id=f92skggSl2#page=15) derives −0.046 as the excess kurtosis expected **for a Gaussian source after normalization**. This is a reference distribution, not an imposed value for arbitrary weights. Attention projections depart much further from it than dense and expert MLP weights.

The method fits 65,536 eight-dimensional vectors on fresh Gaussian samples, starting from a lattice. It assigns indices, refines group scale, propagates errors by block LDLQ using routed calibration activations and factors the remaining residual at rank 14. Only the codebook is independent of the target model. [Table 3](https://openreview.net/pdf?id=f92skggSl2#page=13) prices the two index bits plus scales and factors at 2.1901 bits per routed weight for Mixtral and 2.4288 for Qwen3. The 2.34 shown in [Table 1](https://openreview.net/pdf?id=f92skggSl2#page=7) describes DeepSeek. The caption's assertion that per-model rates vary by at most 0.09 misses Mixtral's roughly 0.15 difference from this reference.

[Tables 4–6](https://openreview.net/pdf?id=f92skggSl2#page=14) make the strongest case for a transfer experiment. With enough vectors per centroid and the authors' seed-selection controls, nearest-codeword distortion differs by at most 0.08% between synthetic and per-model tables. Yet the per-model fit beats the synthetic range on Mixtral by 1.34% on C4 and 4.66% on WikiText2 after the full pipeline. Equal unweighted distortion can put errors along quite different activation directions. [Table 24](https://openreview.net/pdf?id=f92skggSl2#page=27) further shows mean excess perplexity falling from 34.0% to 20.9% to 16.8% as coding dimension rises from one to four to eight at equal per-model rates. The narrower comparison against E8 isolates a much smaller 1.0–3.2% perplexity gain.

## What the reviews distinguish

[boaS](https://openreview.net/forum?id=f92skggSl2&noteId=QogYUQvBSI) credits the statistical checks, questions the increment over a fixed lattice and asks for a deployment case and explanation of Mixtral. The inference that quality was measured only in an unusable configuration is too strong. [Table 23](https://openreview.net/pdf?id=f92skggSl2#page=27) projects 15.59 GB for Mixtral and 79.77 GB for K-EXAONE with quality measured at those settings. These count weights only. Solar-Open2 needs the extra compression of configuration B to fit the stated one-card capacity.

[4TCW](https://openreview.net/forum?id=f92skggSl2&noteId=GgELazsDnE) points specifically to HIGGS and QuIP#'s Gaussian codebooks, asks for matched scope and optimization against complete methods including UniSVQ and QTIP, and notices a potentially small saving. The [51 seconds](https://openreview.net/pdf?id=f92skggSl2#page=19) spent fitting the shared table compare with over twelve hours to quantize K-EXAONE. This is a useful reason to measure the incremental cost of fitting on actual model weights. It does not supply that missing measurement.

[2DAq](https://openreview.net/forum?id=f92skggSl2&noteId=RPXmXVApUs) distinguishes extracting low rank before quantization from correcting the residual afterward. They ask for dense-model tests, learned rotations, stronger VQ and scalar competitors with their training costs, and point to Qwen1.5 where 9.63 to 9.54 perplexity accompanies a decline from 61.29 to 60.59 in four-task accuracy. No default row leads that accuracy measure. [Tables 14–15](https://openreview.net/pdf?id=f92skggSl2#page=22) show batch-one expert GEMV at 0.166–0.618 times FP16 throughput. Shrinking the table and buying more rank at similar rate hurts all four models in [Table 27](https://openreview.net/pdf?id=f92skggSl2#page=29).

The [chair](https://openreview.net/forum?id=f92skggSl2&noteId=kV69GHN8KX) reports additional attention-quantized results, a HIGGS-style comparison, and retained concerns from 4TCW and boaS. Those replies are absent from this archive. The chair accepts the weight-footprint correction but rejects on limited independent contribution, incomplete comparisons and lack of measured serving performance.

## Textbook consequence

Test the Gaussian premise after each stage of the pipeline. Hold codeword assignments fixed and compare raw distortion, activation-weighted error, error after propagation, and residual singular spectra, especially on wide experts. Keep replay interventions internally consistent. [Appendix F](https://openreview.net/pdf?id=f92skggSl2#page=17) shows that swapping expert identities without recomputing weights can itself damage performance. [Table 12](https://openreview.net/pdf?id=f92skggSl2#page=20) also qualifies the claim that gate weighting dominates. On Mixtral GPTQ, restoring identities alone recovers 32.9% of measured damage versus 13.2% for weighting alone, with 35.7% for both. The interventions interact and use information from full-precision states. Treat these as conditional rescue measurements rather than universal causal shares.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [boaS](https://openreview.net/forum?id=f92skggSl2&noteId=QogYUQvBSI) | 60 | substantive | Identifies the gap between transfer distortion and Mixtral perplexity and proposes repositioning around the measurement. Overgeneralizes which capacity estimates require extra quantization. |
| [4TCW](https://openreview.net/forum?id=f92skggSl2&noteId=GgELazsDnE) | 70 | substantive | Links specific prior Gaussian grids to the rotation question and compares fitting time with total quantization time. The cost of model-specific fitting remains unknown. |
| [2DAq](https://openreview.net/forum?id=f92skggSl2&noteId=RPXmXVApUs) | 70 | substantive | Checks a concrete reversal between E8 perplexity and task scores and distinguishes the order of low-rank compensation. Dense transfer remains untested. |

<!-- checked pages=1-31 reviews=all discussion=all -->
