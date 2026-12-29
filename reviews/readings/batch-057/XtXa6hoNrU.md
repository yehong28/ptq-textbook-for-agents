# DFRot — Achieving Outlier-Free and Massive Activation-Free for Rotated LLMs with Refined Rotation

Coverage | Paper: pp. 1–24 of 24 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 12 author replies and 6 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=XtXa6hoNrU#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=XtXa6hoNrU) · [Chair](https://openreview.net/forum?id=XtXa6hoNrU&noteId=PJvvfuA6fI) · [Reject](https://openreview.net/forum?id=XtXa6hoNrU&noteId=Q9CU8OcokL)

## Can the reviewer be right about the geometry and miss the discovery?

A normalized Hadamard transform spreads a single nonzero coordinate evenly. A generic orthogonal transform need not. DFRot asks a harder question. How much of the downstream accuracy gap can be attributed to the rare tokens where that difference matters? Table 1 and §3.2 intervene on precisely those tokens, preserving them at FP16 while quantizing other activations. On Llama 2 7B W4A4KV4, perplexity with a random orthogonal matrix versus randomized Hadamard goes from 7.96 versus 6.27 to 6.17 versus 6.17. The [authors estimate](https://openreview.net/forum?id=XtXa6hoNrU&noteId=yqlpz8cd5U) about 0.1% of tokens are involved.

Appendix F supplies the boundary. For Qwen2 7B W4A4KV16 the gap shrinks from 8.07 versus 7.95 to 7.97 versus 7.91, leaving a residual. Both transforms reduce the example token’s error in Fig. 19. Four-bit KV collapses for both. A useful next control would preserve an equal number of ordinary tokens matched by position. That would help distinguish rare coordinates from special positions in the sequence.

## Which objective did they optimize?

DFRot alternates per-token quantization with an orthogonal Procrustes fit of the shared residual rotation. One sequence supplies 131,072 layer-token observations in Llama 2 7B (Appendix D). These are correlated, and GPTQ separately uses 128 calibration sequences (p. 7).

[GJ5A](https://openreview.net/forum?id=XtXa6hoNrU&noteId=4uGEUEbuPm) spots the missing weights in Eqs. 8 and 10. The [reply](https://openreview.net/forum?id=XtXa6hoNrU&noteId=L4K8BYHoiZ) explains 100 rounds and replication of each massive row γ times. This still differs from Eq. 2 as printed. For three ordinary rows and one massive row at γ = 2, two separate group means give the massive row six times the coefficient of one ordinary row. Replication gives it twice the coefficient. Eq. 3 even changes the second expectation’s domain. The [follow-up](https://openreview.net/forum?id=XtXa6hoNrU&noteId=4HAGAHLczV) also predicts shrinking benefits with better weight quantizers, consistent with Table 2’s smaller GPTQ gains relative to RTN. [The score falls](https://openreview.net/forum?id=XtXa6hoNrU&noteId=fkFGg3SDBw) over missing stronger quantizers, static scaling and smaller models.

[MtcK](https://openreview.net/forum?id=XtXa6hoNrU&noteId=0lrwiY8LlA) questions the terminology, one-layer evidence, scope of the rotation and speed. [Both matrices are orthogonal](https://openreview.net/forum?id=XtXa6hoNrU&noteId=NpWBXdgHoz). The [additional explanation](https://openreview.net/forum?id=XtXa6hoNrU&noteId=hM8OydPuzE) distinguishes setup time from inference. The shared rotation folds into weights. Figure 1 still shows two online transforms inherited from QuaRot. Appendix H expands the layers, though similar counts on either side of equality cannot establish similar error magnitudes. [UiZw](https://openreview.net/forum?id=XtXa6hoNrU&noteId=91E6p1GBBE) presses the clustering analogy and [precision definitions](https://openreview.net/forum?id=XtXa6hoNrU&noteId=ld8eR7GIEt). The [centers are per-token reconstructions](https://openreview.net/forum?id=XtXa6hoNrU&noteId=eToGlSRoTY). The [optimized activations](https://openreview.net/forum?id=XtXa6hoNrU&noteId=0a7iDjZzJd) feed linear layers. Weight and cache quantizers remain separate.

## When a rival wins, test the explanation both ways

[6qo1](https://openreview.net/forum?id=XtXa6hoNrU&noteId=mbdRt6Mo9Y) dismisses the geometry as obvious but [presses the comparison](https://openreview.net/forum?id=XtXa6hoNrU&noteId=VAdI5SqX9n). [Different rotation placement](https://openreview.net/forum?id=XtXa6hoNrU&noteId=08zelc3wKG) complicates DuQuant comparisons. The [shared dense rotation](https://openreview.net/forum?id=XtXa6hoNrU&noteId=k0pTwQrkA8) and [fused implementation](https://openreview.net/forum?id=XtXa6hoNrU&noteId=FUrCQK2WgZ) clarify costs. SpinQuant remains relevant. It wins Llama 2 7B GPTQ W4A4KV4 perplexity 5.94 versus 6.21 (Appendix C).

When [the authors suggest overfitting](https://openreview.net/forum?id=XtXa6hoNrU&noteId=Sjf7Jiw73l), [6qo1 asks for alternate calibration](https://openreview.net/forum?id=XtXa6hoNrU&noteId=nJ7I9WhJpI). The [new SpinQuant RTN results](https://openreview.net/forum?id=XtXa6hoNrU&noteId=qftdHgdrrV) show WikiText calibration wins on WikiText, 6.20 versus 6.57, while C4 wins on C4, 8.13 versus 8.38. Average task scores differ by 0.14 points. That establishes domain sensitivity. Without the same crossed comparison for DFRot, it cannot explain away the rival’s advantage. The [chair](https://openreview.net/forum?id=XtXa6hoNrU&noteId=PJvvfuA6fI) credits the intervention while rejecting the paper over the method comparisons and range of model sizes.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [GJ5A](https://openreview.net/forum?id=XtXa6hoNrU&noteId=4uGEUEbuPm) | 80 | substantive | Traces a missing weight across equations, catches the iteration mismatch and explains why smaller models matter. The predicted effect of a stronger quantizer remains open. |
| [MtcK](https://openreview.net/forum?id=XtXa6hoNrU&noteId=0lrwiY8LlA) | 70 | substantive | Independently compares a specific SpinQuant row and asks about ambiguity in the sample of layers. The inference objection is partly resolved by weight folding. |
| [UiZw](https://openreview.net/forum?id=XtXa6hoNrU&noteId=91E6p1GBBE) | 60 | mixed | Identifies the ambiguous clustering analogy and elicits a precise distinction between linear inputs and cache tensors. Some proposed baselines address a different operation. |
| [6qo1](https://openreview.net/forum?id=XtXa6hoNrU&noteId=mbdRt6Mo9Y) | 80 | substantive | Revisits Appendix C, spots the stale method name and designs the cross-domain test. Underestimates the difference between geometric intuition and downstream causal evidence. |

<!-- checked pages=1-24 reviews=all discussion=all -->
