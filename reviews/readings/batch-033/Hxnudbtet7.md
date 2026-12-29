# Lossy Compressive Text Autoencoders

Coverage | Paper: pp. 1–26 of 26 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=Hxnudbtet7#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=Hxnudbtet7) · [Chair](https://openreview.net/forum?id=Hxnudbtet7&noteId=2rpJVEYQg3) · [Reject](https://openreview.net/forum?id=Hxnudbtet7&noteId=sqFcz54e3h)

## When good copying makes a weak representation

The authors want compact discrete representations that preserve text meaning. Their bidirectional encoder shrinks the sequence progressively, a non-autoregressive upscaler reconstructs intermediate states and an autoregressive decoder recovers text (pp. 3–4). Before quantization, a residual projection alone raises CLS pooling BLEU from 0.20 to 0.80. Adding upscaler supervision to the multiresolution model yields 0.91 BLEU but a slightly lower semantic judge score than that improved CLS baseline (5.78 versus 5.90, Table 1). Those intervals overlap.

At 9.63 bits per token, vector quantization on short temporal chunks gives 0.76 BLEU versus 0.33 for product residual quantization of the pooled vector (Table 2, p. 5). The branches also differ in temporal resolution. Table 8 (p. 22) is revealing. At the same rate, jointly increasing chunk length, width and quantizer depth from 8/24/7 to 64/192/56 drops BLEU from 0.76 to 0.11. Temporal locality is worth investigating separately from quantizer choice.

## What does a high score buy?

[EGv6](https://openreview.net/forum?id=Hxnudbtet7&noteId=qBoMzqpSwM) catches a change in the budget. Table 5 (p. 8) fixes nominal capacity at 11 bits per token. With a separate 1.6B entropy model, estimated rates increase from 9.93 to 10.62 as the autoencoder grows from 0.6B to 4.3B. Compare models at matched realized rates and measure files including framing, with shared model costs amortized separately. At 2.24 bits per byte the largest lossy model competes against Zstandard level 22 at 2.22 losslessly and neural lossless estimates at 0.85–0.96. The reviewer also asks for blinded human ratings and a different judge on final outputs.

[N2hi](https://openreview.net/forum?id=Hxnudbtet7&noteId=xmfy2jxpLc) requests the closest prior architectures under shared data, training and rate constraints, independent QA evaluation, and end-to-end latency and memory including entropy modeling. On MS MARCO, reconstructed and unmodified text both reach 0.64 for the larger models. The same Qwen model extracts and grades the answer (p. 9). The weaker semantic similarity result uses a modified pooled autoencoder. Stochastic depth also underperforms fixed-depth training (p. 5), leaving flexible rate control open.

[FRCx](https://openreview.net/forum?id=Hxnudbtet7&noteId=cPyewJdau2) asks why the entropy model saves so little and identifies copying as the unexplored finding. The reviewer names Funnel and Hourglass Transformers and missing context compressors, and flags entity substitutions and overlap between synthetic-data and judge families. Verb corruption retains 0.72 BLEU yet scores 2.03/10 (p. 7). Appendix A shows a reconstructed treaty date changing by a millennium (p. 18). These examples establish possible error types. They cannot estimate their prevalence in the final system.

## A sharper experiment

The [chair](https://openreview.net/forum?id=Hxnudbtet7&noteId=2rpJVEYQg3) credits the ablations before [rejection](https://openreview.net/forum?id=Hxnudbtet7&noteId=sqFcz54e3h). No reply is archived. At matched coded bytes, perturb a single name, relation or negation and also paraphrase the surrounding passage. Separately measure exact detail retention, agreement of latent neighbors under paraphrase and recovery of the changed answer. That would test which bits carry lexical identity and which support retrieval.

Authors disclose AI-generated synthetic data including round-trip translation (pp. 22–24), judging and prose editing (p. 10).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [EGv6](https://openreview.net/forum?id=Hxnudbtet7&noteId=qBoMzqpSwM) | 70 | substantive | Finds the rate drift hidden under the same nominal capacity and distinguishes synthetic judge controls from final reconstructions. No measured bitstreams or human validation followed. |
| [N2hi](https://openreview.net/forum?id=Hxnudbtet7&noteId=xmfy2jxpLc) | 60 | substantive | Links stochastic-rate failures and the extra entropy model to practical evaluation. Leaves open the intended application and acceptable distortion. |
| [FRCx](https://openreview.net/forum?id=Hxnudbtet7&noteId=cPyewJdau2) | 60 | substantive | Identifies a small entropy gain, copying and missing multiscale precedents. Offers no direct test separating predictable structure from literal copying. |

<!-- checked pages=1-26 reviews=all discussion=all -->
