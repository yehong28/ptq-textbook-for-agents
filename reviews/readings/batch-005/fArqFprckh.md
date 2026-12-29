# HEAT — Faster Fully Homomorphic Inference via Approximations-Weights Co-Adaptation

Coverage | Paper: pp. 1–29 of 29 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: reviewer follow-up, chair report and decision. No archived author replies despite references to additional experiments in the discussion.

[Manuscript](https://openreview.net/pdf?id=fArqFprckh#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=fArqFprckh) · [Chair](https://openreview.net/forum?id=fArqFprckh&noteId=CmKzwuXpW9) · [Reject](https://openreview.net/forum?id=fArqFprckh&noteId=TBl1XQ6BvW)

## A reference model can move during the experiment

HEAT asks how much numerical approximation a model can learn to tolerate during encrypted inference. During plaintext fine-tuning, each iterative approximation has a distribution over candidate stopping points. The forward pass takes their weighted average. A range penalty controls activations, a prior favors fewer iterations, and a final phase locks each site to its most probable count and tunes the weights again (§3, pp. 4–5, Table 4, p. 22). At deployment each site takes the same number of steps for every input. The QAT analogy compares bounded errors at fixed weights. Appendix B (especially p. 18) explicitly excludes equivalent training trajectories or a guarantee about encrypted top-1 predictions.

The reported GPT-2 latency drops from 54.3 to 37.6 seconds per token. Top-1 agreement rises from 70.3% to 82.9% over 64 teacher-forced sequences of 128 positions (Table 1, p. 7). Each encrypted system is compared with **its own** plaintext model. Appendix E.7 (pp. 28–29) illustrates why this matters. In four short free-running examples, HEAT’s encrypted and plaintext continuations agree throughout three. The original pretrained model diverges from HEAT within seven tokens on every prompt. Preserving a computation and preserving a model’s behavior are separate outcomes.

## Three ways to price a new training method

[cjHN](https://openreview.net/forum?id=fArqFprckh&noteId=ez4VTqwUWm) computed the contribution already available from activation-range training alone. At 43.6 seconds per token (Table 2, p. 9), it captures 10.7 of the observed 16.7 seconds saved, about 64%. That leaves six seconds for the rest of the recipe jointly. The range-only arm has five collapsed sequences versus zero for HEAT. Its top-1 agreement is missing and the captions on pp. 7–8 describe collapse differently. Perplexity omits collapsed sequences. The reviewer asked for matched controls starting from that same checkpoint, additional numerical settings and independent data. C4 perplexity actually rises from 28.0 to 29.8 in plaintext (Table 7, p. 26).

[JAeW](https://openreview.net/forum?id=fArqFprckh&noteId=qAVO6QPpBi) proposed a different control. Spend the same training budget on the exact plaintext model, then apply calibration or ATLAS to those weights. This measures what additional training buys before any adaptation to solver error. The frozen-weight search in Appendix E.4 (pp. 25–26) cannot answer that question.

[1dCK](https://openreview.net/forum?id=fArqFprckh&noteId=79xbFyuTBp) asked how the advantage compares to fine-tuning with replacements for nonlinearities, how site savings translate to latency, and whether fixed counts per family would suffice. Two LayerNorm families do converge to uniform depths within each family (p. 23). The [follow-up](https://openreview.net/forum?id=fArqFprckh&noteId=YhGwHRvB8E) challenges the comparator training-cost account and asks whether HEAT adds anything after replacement.

The [chair](https://openreview.net/forum?id=fArqFprckh&noteId=CmKzwuXpW9) reports a faster Powerformer comparison in rebuttal and persistent weak rejections. That comparison is secondhand here. The manuscript also includes a deployed ViT test (Table 5, p. 25) and larger GPT-2 models tested in plaintext (Table 9, p. 28). The limitation to small GPT-2 applies to the main encrypted language comparison. A convincing preservation study would score both systems against one fixed teacher **and** their own numerical references, alongside an independent task metric.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [1dCK](https://openreview.net/forum?id=fArqFprckh&noteId=79xbFyuTBp) | 60 | substantive | Asks how local savings translate to latency and requests comparison with an adapted model. No independent timing evidence. |
| [cjHN](https://openreview.net/forum?id=fArqFprckh&noteId=ez4VTqwUWm) | 70 | substantive | Reconstructs the gain already available from range training at the same latency. Isolates credit for the new contribution. |
| [JAeW](https://openreview.net/forum?id=fArqFprckh&noteId=qAVO6QPpBi) | 70 | substantive | Proposes a matched training budget on the unmodified model followed by existing calibration. This isolates the benefit of extra training. |

<!-- checked pages=1-29 reviews=all discussion=all -->
