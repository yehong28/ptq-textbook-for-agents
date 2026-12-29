# EfficientQAT — Efficient Quantization-Aware Training for Large Language Models

Coverage | Paper: pp. 1–22 of 22 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=6Mdvq0bPyG#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=6Mdvq0bPyG) · [Chair](https://openreview.net/forum?id=6Mdvq0bPyG&noteId=7gjyN0jxmy) · [Reject](https://openreview.net/forum?id=6Mdvq0bPyG&noteId=Eoa8ODiE0l)

## Which part of a two-stage recipe earns its training budget?

EfficientQAT splits two expensive properties of quantization-aware training across stages. Block-AP can change the floating weights as well as the group scales and zero points, but reconstructs only one transformer block at a time. E2E-QP propagates errors through the whole model but normally adjusts just the scales. The stored integer weights stay fixed, so this second derivative with respect to scale is simply the integer weight minus its zero point (pp. 3–5). On Llama-2-70B the two stages reportedly take 26.6 and 14.3 hours on one A100, with 29.9 and 34.2 GB respectively for two-bit weights (Table 8). Table 10 measures matrix-vector kernels. A full generation speedup would require a separate measurement.

The strongest controlled result is Table 6 (p. 8). At two bits and groups of 64 on Llama-2-7B, optimizing weights, scales and zeros gives 58.99 average accuracy at 8.5 GB. Substituting trainable rounding for the weights gives 57.14 at 9.3 GB, with 208.7 million trainable parameters in either case. Thus retaining an auxiliary rounding tensor can be more expensive than updating weights directly. Table 5’s scale tuning then lifts accuracy to 60.14. Table 7 finds little further gain from updating zeros despite raising storage from 2.28 to 2.50 bits per quantized weight.

## A stronger ablation than dropping a stage

[14pf](https://openreview.net/forum?id=6Mdvq0bPyG&noteId=qeLjIOWej7) proposes **keeping stage two and changing who supplies stage one**. Try GPTQ or AWQ followed by identical scale updates. The 55.71 scale-only result in Table 5 leaves this unanswered. The reviewer also asks about baseline calibration size, activation precision and LoRA cost. The concern about data matters. Each stage uses 4,096 RedPajama sequences, of lengths 2,048 and 4,096 respectively. Appendix D mixes published and rerun results without establishing common exposure. Yet the claim that switching to C4 hurts is too broad. Table 13’s two-bit block-only accuracy rises from 58.99 to 59.24.

[u4Hv](https://openreview.net/forum?id=6Mdvq0bPyG&noteId=ybvygIBHJL) asks for the opposite control. Train all blocks jointly with the same data and without distillation on a size that fits both schedules. Sequential training saves peak memory, but the total time depends on how often activations are computed and reused. Table 9 compares methods with different workloads. AWQ’s 73.65 versus 72.42 on three-bit Llama-3-70B (Table 16) also gives a concrete case where extra training fails to pay.

[6j3y](https://openreview.net/forum?id=6Mdvq0bPyG&noteId=XvHssWoXM8) questions sample parity and notes stronger vector methods. Table 15 does place EfficientQAT at 64.27 versus RTN’s 64.52 on four-bit Llama-2-7B, but GPTQ is lower at 64.24. A separate discrepancy matters at two bits. The five Llama-2-13B group-64 scores in Table 17 average 63.48, against 64.48 in Table 1. Broad claims of mismatched activation formats require checking the exact baseline runs. A method supporting both formats does not identify which was tested.

The [chair rejects](https://openreview.net/forum?id=6Mdvq0bPyG&noteId=7gjyN0jxmy) over novelty and unresolved controls. No rebuttal is archived. A useful comparison would report accuracy before and after identical scale tuning for every initializer, plus the cost of reaching each point. This would separate the value of unrestricted local training from the transferability of the global repair.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [14pf](https://openreview.net/forum?id=6Mdvq0bPyG&noteId=qeLjIOWej7) | 70 | substantive | Proposes a precise initializer swap and connects sample sensitivity to baseline budgets. Misreads the direction of some C4 changes. |
| [u4Hv](https://openreview.net/forum?id=6Mdvq0bPyG&noteId=ybvygIBHJL) | 70 | substantive | Identifies an undistilled joint-training control and explains why peak memory alone cannot imply less total work. Leaves the size at which both schedules fit open. |
| [6j3y](https://openreview.net/forum?id=6Mdvq0bPyG&noteId=XvHssWoXM8) | 60 | mixed | Flags sample budgets and vector competitors, but labels the four-bit score last when another row is lower and does not establish the activation formats. |

<!-- checked pages=1-22 reviews=all discussion=all -->
