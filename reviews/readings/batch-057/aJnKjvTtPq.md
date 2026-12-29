# Low Rank Quantization Adaptation for Large Language Model

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 5/5 | Discussion: all 10 author replies and 8 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=aJnKjvTtPq#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=aJnKjvTtPq) · [Chair](https://openreview.net/forum?id=aJnKjvTtPq&noteId=2rC9JyjO8p) · [Reject](https://openreview.net/forum?id=aJnKjvTtPq&noteId=ez0APIaQc5)

## When can the second adapter really be merged?

LoQA starts with frozen GPTQ codes. QA-LoRA shifts a group's floating offset. HQ-LoRA adds a second low-rank adapter to change its scale, with QBAS adjusting the coefficient for the integer range (Eqs. 3–10, pp. 5–6). This creates a practical opportunity when the destination kernel allows only a floating scale. It also creates a stricter test than measuring accuracy after fine-tuning.

[n8i8](https://openreview.net/forum?id=aJnKjvTtPq&noteId=o3e2y5skYd) requests a clearer diagram and an explanation of the two branches. The [reply](https://openreview.net/forum?id=aJnKjvTtPq&noteId=NUVzZEHRSc) adds the group-size-one example. The hard case starts at two. For codes (0, 1) and input (1, −1), the pooled input is zero but the scale contribution after a unit scale change is −1. As extracted, Eq. 6 applies an expanded weight matrix to a reduced input, leaving a dimension mismatch. In addition, applying the offset update to group averages requires compensating for the group size when merging into repeated offsets. Verify trained and exported outputs on unequal inputs within each group. This is a concern with the stated derivation. I did not test the code.

## Which alternative explanation survives?

[FBJK](https://openreview.net/forum?id=aJnKjvTtPq&noteId=wBvZXHgkl9) asks about parameter count and fixed scaling. The [authors](https://openreview.net/forum?id=aJnKjvTtPq&noteId=rvd0w2Rc8b) confirm rank 64 for main comparisons and a shared alpha. At equal rank two branches cost more. Table 7's two rank-32 branches beat one rank-64 branch on four-bit Flan MMLU, 46.9 versus 45.2. This supports a better allocation of parameters. The [half-count claim](https://openreview.net/forum?id=aJnKjvTtPq&noteId=fqUhfBYXdm) needs the rank-128 comparator. [FBJK remains skeptical](https://openreview.net/forum?id=aJnKjvTtPq&noteId=QL4nwV8yXy) about broader gains. Table 5 gives 65.0 to 65.6 on commonsense tasks and disagrees with the [reply](https://openreview.net/forum?id=aJnKjvTtPq&noteId=Og8Vt2Ft0O) on the Alpaca QA-LoRA baseline, 62.9 versus 61.8.

[2qNk](https://openreview.net/forum?id=aJnKjvTtPq&noteId=pH2sP2V64j) questions novelty, GPTQ-only coverage, model transfer and presentation. After the [kernel argument](https://openreview.net/forum?id=aJnKjvTtPq&noteId=CFVLUYFK6h), the [reviewer proposes learning rate and initialization](https://openreview.net/forum?id=aJnKjvTtPq&noteId=wJd6CILmr2) as rival explanations for the update magnitudes. A [four-bit comparison](https://openreview.net/forum?id=aJnKjvTtPq&noteId=37TUJm2swU) gives 45.9 with learning rate divided by 15 versus 47.4 with QBAS. Scaling a forward branch changes the predictions and future gradients. The SGD calculation only equates rescaling a given gradient to changing its step size. Tune both alternatives under equal budgets. [2qNk moves from 3 to 5](https://openreview.net/forum?id=aJnKjvTtPq&noteId=QFqadlfcbI).

## What is the deployment result?

[n8i8 disputes](https://openreview.net/forum?id=aJnKjvTtPq&noteId=cUcgseKeps) the low 5.99% GSM8K baseline. The [unquantized base](https://openreview.net/forum?id=aJnKjvTtPq&noteId=TRUisiOcC7) gets 5.00% versus 37.68% for instruction tuning, shifting attention toward format and model choice. [45yq](https://openreview.net/forum?id=aJnKjvTtPq&noteId=MHCCD6spDH) asks about production and training overhead. The [reply](https://openreview.net/forum?id=aJnKjvTtPq&noteId=9heHdKfksm) and Table 11 give 21 versus 16 hours at four bits. [jKth](https://openreview.net/forum?id=aJnKjvTtPq&noteId=HxP7yhtwW2) wants broader analysis beyond grouped formats and actual timing. The [Marlin figures](https://openreview.net/forum?id=aJnKjvTtPq&noteId=hCKkkv7uq6) in Table 12 concern group 128 on A100, while main results use group 32. [jKth](https://openreview.net/forum?id=aJnKjvTtPq&noteId=XM2iAfIgqD) and the [chair](https://openreview.net/forum?id=aJnKjvTtPq&noteId=2rC9JyjO8p) prioritize novelty. The strongest differentiator would be accuracy retained after export under a kernel restriction that excludes the closest alternative.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [n8i8](https://openreview.net/forum?id=aJnKjvTtPq&noteId=o3e2y5skYd) | 70 | substantive | Proposes domain-specific tests and flags the new GSM8K baseline, prompting a format control. The ranking of training efficiency over QA-LoRA conflicts with Table 11. |
| [FBJK](https://openreview.net/forum?id=aJnKjvTtPq&noteId=wBvZXHgkl9) | 70 | substantive | Distinguishes adapter budget from performance and presses on small off-benchmark gains. Two sets of factors do not double measured total cost. |
| [2qNk](https://openreview.net/forum?id=aJnKjvTtPq&noteId=pH2sP2V64j) | 70 | substantive | Tests the interpretation of new magnitude plots with concrete alternatives and changes score. Misreads validation loss as training loss. |
| [45yq](https://openreview.net/forum?id=aJnKjvTtPq&noteId=MHCCD6spDH) | 50 | mixed | Asks about production cost while accepting broad accuracy and efficiency claims despite training overhead. |
| [jKth](https://openreview.net/forum?id=aJnKjvTtPq&noteId=HxP7yhtwW2) | 60 | mixed | Spots missing parallel labels for adapters and the groupwise restriction. Gives little detail on what new analysis would alter the verdict. |

<!-- checked pages=1-19 reviews=all discussion=all -->
