# LinQuant — Functional Invariances for Low-Precision Linear Recurrences

Coverage | Paper: pp. 1–41 of 41 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 9 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=6egpMpGwZE#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=6egpMpGwZE) · [Chair](https://openreview.net/forum?id=6egpMpGwZE&noteId=4AJAc6EjwK) · [Accept](https://openreview.net/forum?id=6egpMpGwZE&noteId=1c6TyXc3bu)

## When does a useless transformation become essential?

The authors identify seven ways to write the same recurrent computation before quantization. A global query-key rotation must commute with decay, and ordinary reciprocal rescaling breaks the delta-rule erasure. Value axes allow more freedom. Per-channel scales cancel consistent value rescaling exactly in ideal arithmetic (Appendix C, pp. 15–16). A subsequent rotation can mix those channels before the scale is chosen. That alters the quantizer’s input even though the composite transformation remains reversible.

The controlled models in Table 7, p. 26 distinguish an INT8 copy used for state reads from actually carrying rounded values into later updates. Algorithm 3, p. 19 uses fixed-point carry for production Mamba-2. Table 2 improves 8B perplexity from 7.620 to 7.435 at matched prefill latency, mostly from rotating queries and keys. The 2.7B case worsens slightly when adding rescaling to rotation. Table 23 shows limited zero-shot gains.

[QUYz](https://openreview.net/forum?id=6egpMpGwZE&noteId=n572LhBuRC) identifies that the most novel redistributions help mainly at coarse scales one could avoid. The [new tests](https://openreview.net/forum?id=6egpMpGwZE&noteId=hRCsfLvy3b) report that the placement of decay raises recovery from 79% to 86% on Nemotron-H Reasoning with just the recurrence quantized. The [packed INT4 path](https://openreview.net/forum?id=6egpMpGwZE&noteId=gXs3bv2nPD) speeds up some shapes but leaves Kimi Linear at 8.033 against 5.519. The [response on prior rotations, alternative calibration and timing](https://openreview.net/forum?id=6egpMpGwZE&noteId=GbUgpB3d2e) explains the state-write distinction and revises canonical-storage overhead on A100 from roughly 14× to at most 3× after tuning. Appendix B.1 already describes autotuning, so request both launch configurations. Learned transforms remain open. [Raised to 3](https://openreview.net/forum?id=6egpMpGwZE&noteId=vtCStJ4n3v).

[9yKu](https://openreview.net/forum?id=6egpMpGwZE&noteId=shlJ5jnPPx) predicts increasing long-context loss and questions the late-layer explanation for rotation errors. [Matched retrieval](https://openreview.net/forum?id=6egpMpGwZE&noteId=N4MVbAQ2sD) at 8k on Nemotron-H Base gives 91.2% versus 71.0% for SSDi8. On Mamba-2 1.3B rotation reduces relative error before normalization but increases it afterward. Most excess occurs in the first two thirds. Delta models receive additional tests, while FP8 remains open. [Raised to 4](https://openreview.net/forum?id=6egpMpGwZE&noteId=E91XmGLn5V).

[tnDw](https://openreview.net/forum?id=6egpMpGwZE&noteId=NPMDuZBFju) asks about hybrid models, interaction, overhead and decoding. The [reply](https://openreview.net/forum?id=6egpMpGwZE&noteId=LLrXRM7jFy) reports 1% and −1% recovery for value rescaling and rotation alone on Qwen3.5-9B, yet 83% together. Moving the write gate helps alone and slightly hurts the pair. The absolute change is 7.029 to 6.990. [Score held](https://openreview.net/forum?id=6egpMpGwZE&noteId=yAq6YDNL5x). A search retaining only individually helpful steps would miss this pair. Include ordered combinations whenever one operation changes the axes of another.

The [chair](https://openreview.net/forum?id=6egpMpGwZE&noteId=4AJAc6EjwK) credits the [expanded tests](https://openreview.net/forum?id=6egpMpGwZE&noteId=DbWImA4twu). Retain prefill and segment timing boundaries. Page 10 discloses extensive author AI assistance with mathematical claims and proof ingredients, hypotheses, experiments, code, interpretation, literature and writing. It excludes translation.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [QUYz](https://openreview.net/forum?id=6egpMpGwZE&noteId=n572LhBuRC) | 80 | substantive | Reconstructs gap closure and questions an expensive setting using scale constraints and downstream tables. Understates the relevance of testing both decay endpoints. |
| [9yKu](https://openreview.net/forum?id=6egpMpGwZE&noteId=shlJ5jnPPx) | 70 | substantive | Uses the distinction between read and carry to predict length sensitivity and proposes a direct normalization control. FP8 remains a conjecture. |
| [tnDw](https://openreview.net/forum?id=6egpMpGwZE&noteId=NPMDuZBFju) | 60 | substantive | Asks how interactions enter transformation selection and what the combined kernel costs. Does not predict a particular pair. |

<!-- checked pages=1-41 reviews=all discussion=all -->
