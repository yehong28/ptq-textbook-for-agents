# Compresso — Structured Pruning with Collaborative Prompting Learns Compact Large Language Models

Coverage | Paper: pp. 1–17 of 17 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 16 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=ktiikNTgK5#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=ktiikNTgK5) · [Chair](https://openreview.net/forum?id=ktiikNTgK5&noteId=SrHYIOoQ5b) · [Reject](https://openreview.net/forum?id=ktiikNTgK5&noteId=26O4WcrrkX)

## A missing cell changes what a prompt experiment means

Compresso freezes LLaMA, learns low-rank updates alongside masks for attention heads, intermediate units and shared hidden dimensions, and includes an instruction about pruning during training and inference (§§3.2–4.1, pp. 4–6). The authors aim to recover quality through both adaptation and better structural choices. They report GPT-4 assistance in crafting the experimental prompt and 52k GPT4-Alpaca instruction examples. This describes the experiment and says nothing about review authorship. At 5.4B parameters the model improves reading comprehension from 57.73 to 60.35 but falls from 36.80 to 31.90 on MMLU (Tables 3–4). The printed Eq. 3 counts retained parameters when a mask of one means keep. A pruning fraction requires taking the complement.

[FZK6](https://openreview.net/forum?id=ktiikNTgK5&noteId=aybpHM9uiV) asks for the missing condition where neither stage sees the prompt. The [response](https://openreview.net/forum?id=ktiikNTgK5&noteId=YCTCHL5Ybx) and revised Table 6 (p. 9) allow a difference-of-differences calculation on commonsense reasoning.

| Training | Inference without prefix | Inference with prefix |
| --- | ---: | ---: |
| Without prefix | 57.09 | 57.36 |
| With prefix | 56.07 | 60.09 |

Training with the prefix helps by 2.73 points when it reappears at inference and hurts by 1.02 when absent. This 3.75-point interaction could reflect compatibility with training format. On MMLU the corresponding effects are 2.60 and 2.39, suggesting a more persistent training benefit. The authors also [add baselines](https://openreview.net/forum?id=ktiikNTgK5&noteId=0WHWRZ9X2E) and [trace a 4.5B BBH reversal](https://openreview.net/forum?id=ktiikNTgK5&noteId=SYIHeqxuR5) to smaller prompt gains on algorithmic tasks after tuning. FZK6 [raises 3 to 5](https://openreview.net/forum?id=ktiikNTgK5&noteId=J7EcPSlYXT), retaining novelty concerns. The [authors](https://openreview.net/forum?id=ktiikNTgK5&noteId=8oSlREKBGP) acknowledge limited explanation.

## Does a prefix change which weights survive?

[dFpf](https://openreview.net/forum?id=ktiikNTgK5&noteId=DdpAOQvNRo) calls out the instruction data, serving cost and scope. With [matched recovery data](https://openreview.net/forum?id=ktiikNTgK5&noteId=VviS1naRfe), 5.4B LLM-Pruner's reading score rises from 48.92 to 50.35. A substantial gap survives. More revealingly, a [SparseGPT experiment](https://openreview.net/forum?id=ktiikNTgK5&noteId=VdyHKKtz79) improves unstructured 50% sparsity commonsense scores from 54.59 to 57.25. Appendix A.1 describes prompting during fine-tuning after pruning. That gain can occur with masks already selected. The [256-token prefix](https://openreview.net/forum?id=ktiikNTgK5&noteId=YsCf768b2i) raises reported 5.4B latency from 170.76 to 180.81 ms across a ten-question test. Table 10's 195.58 ms baseline implies about 1.08× speedup with the prefix.

[VBbn](https://openreview.net/forum?id=ktiikNTgK5&noteId=nI3mocGwMG) asks which structures survive and whether gains extend to uncovered domains. The [reply](https://openreview.net/forum?id=ktiikNTgK5&noteId=CXpFVUrdaP) and Table 11 show heavy late head removal. [Six selected tasks](https://openreview.net/forum?id=ktiikNTgK5&noteId=rwZrq1t76g) hide losses on five behind a large Dyck-language gain. [Scaling limits](https://openreview.net/forum?id=ktiikNTgK5&noteId=GAvYmAir5T) remain. [uGct](https://openreview.net/forum?id=ktiikNTgK5&noteId=0gVMU7H0QP) misclassifies the method as one-shot but elicits [prior-art distinctions](https://openreview.net/forum?id=ktiikNTgK5&noteId=wGFpu3FQWS), [adapted comparisons](https://openreview.net/forum?id=ktiikNTgK5&noteId=FJ1EecmgjI), a [mask optimizer sweep](https://openreview.net/forum?id=ktiikNTgK5&noteId=L2JpmVw1wi) and [clarification](https://openreview.net/forum?id=ktiikNTgK5&noteId=Zx4mp4dCYR) that joint optimization is the change to LoRA.

The [chair](https://openreview.net/forum?id=ktiikNTgK5&noteId=SrHYIOoQ5b) finds the comparison and mechanism insufficient after [revision](https://openreview.net/forum?id=ktiikNTgK5&noteId=WWU6v931pX). Repeat the matrix with a length-matched neutral instruction and cross the resulting masks with a common recovery procedure. That would test whether pruning-specific wording improves the retained structure.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [FZK6](https://openreview.net/forum?id=ktiikNTgK5&noteId=aybpHM9uiV) | 70 | substantive | Finds the empty factorial cell and asks about the tuning reversal. The later score change gives few reasons for residual doubts. |
| [dFpf](https://openreview.net/forum?id=ktiikNTgK5&noteId=DdpAOQvNRo) | 70 | substantive | Identifies mismatched recovery data and asks for different sparsity patterns and serving costs. The comparisons still differ in total training. |
| [VBbn](https://openreview.net/forum?id=ktiikNTgK5&noteId=nI3mocGwMG) | 50 | mixed | Requests exact architectures, latency and evidence beyond the tuning data. Accepts the proposed mechanism and broad superiority despite uneven task scores. |
| [uGct](https://openreview.net/forum?id=ktiikNTgK5&noteId=0gVMU7H0QP) | 60 | mixed | Gets a concrete optimizer sensitivity test and asks how LoRA differs. The one-shot description and loosely matched comparators weaken the critique. |

<!-- checked pages=1-17 reviews=all discussion=all -->
