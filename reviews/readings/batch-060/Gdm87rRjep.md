# Compress, Then Prompt — Improving Accuracy-Efficiency Trade-off of LLM Inference with Transferable Prompt

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 9 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=Gdm87rRjep#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=Gdm87rRjep) · [Chair](https://openreview.net/forum?id=Gdm87rRjep&noteId=9ToqpHjis1) · [Reject](https://openreview.net/forum?id=Gdm87rRjep&noteId=G12gRx7ebF)

## Can one prefix repair many kinds of damage?

The idea began with three questions. A written warning about possible weight errors improves two replies from a pruned model and derails a third (Fig. 1, p. 2). The trainable version freezes a compressed model, prepends 100 embeddings and optimizes next-token likelihood on C4 (Eq. 1, pp. 5–7). Appendix D's nearest-word analysis finds weak lexical matches. There is no evidence that a learned prefix communicates the warning or that the model can inspect its own weights.

[ARdA](https://openreview.net/forum?id=Gdm87rRjep&noteId=HZCCf6dHlp) appreciates transfer and requests baseline labels, which the [authors add](https://openreview.net/forum?id=Gdm87rRjep&noteId=fP0bw7DFUR). The direction of transfer matters. Figure 5, p. 13 shows C4 perplexity of 127.3 transferring from two to three bits, much worse than 10.74 without a prefix. Three to two bits is even worse. The jointly pruned, four-bit model improves from 9.67 to 7.31 on WikiText-2, still behind the original 6.34 (Table 3). Nominal eightfold compression excludes any sparse indexing expense.

[QUfQ](https://openreview.net/forum?id=Gdm87rRjep&noteId=tkBwYOiDKY) asks how much learning a reusable prefix saves and requests conventional tuning and other families. The [cost reply](https://openreview.net/forum?id=Gdm87rRjep&noteId=iJb1f28wwh) estimates five hours on four GPUs per avoided run. The [added tests](https://openreview.net/forum?id=Gdm87rRjep&noteId=cOblM9k5Cj) include BLOOM and an unusually informative failure. On three-bit LLaMA, PTB perplexity moves from 15.74 to 10.81 with a C4 prefix and **294.16** with a WikiText-2 prefix. Direct PTB training gives 7.76. [QUfQ raises the score](https://openreview.net/forum?id=Gdm87rRjep&noteId=k5WWcNTHYp) and the [authors elevate the comparison](https://openreview.net/forum?id=Gdm87rRjep&noteId=Z6UubKuTZr) to Tables 1–2, p. 8. One bad source domain cannot establish a universal failure of conventional tuning.

## A better baseline changes the question

[jG4W](https://openreview.net/forum?id=Gdm87rRjep&noteId=u62iUU5C7A) wants evidence beyond perplexity and a distinction from ordinary prompt learning. The [novelty reply](https://openreview.net/forum?id=Gdm87rRjep&noteId=3hAp5D4s5N) claims a transfer discovery. The [task reply](https://openreview.net/forum?id=Gdm87rRjep&noteId=8HAyZiD4LG) points to existing Table 5, p. 15. At two bits PIQA improves from 0.491 to 0.563 while OpenBookQA slips from 0.354 to 0.350. Captioning remains untested.

[34kz](https://openreview.net/forum?id=Gdm87rRjep&noteId=irgHivdYRq) asks for LoRA, newer models and cross-model tests. The [authors](https://openreview.net/forum?id=Gdm87rRjep&noteId=Xg37lHh5R1) defend empirical novelty and [add LoRA comparisons](https://openreview.net/forum?id=Gdm87rRjep&noteId=xdAVzjlmdy). Tables 6–7 favor prompts over one rank-32 recipe. Compatible dimensions alone cannot demonstrate cross-model transfer. In a [follow-up](https://openreview.net/forum?id=Gdm87rRjep&noteId=kcwro9rCrE), 34kz asks whether the ordering changes with compression after tuning both contenders. The [revision](https://openreview.net/forum?id=Gdm87rRjep&noteId=NpjMWGGu3k) leaves this open, consistent with the [chair's concern](https://openreview.net/forum?id=Gdm87rRjep&noteId=9ToqpHjis1). Cross full and compressed weights with matched prefix and adapter searches on identical data. Measure their incremental gains over each model's untreated baseline. A full model also benefits from tuning, so beating an untreated full model cannot isolate compression repair.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [ARdA](https://openreview.net/forum?id=Gdm87rRjep&noteId=HZCCf6dHlp) | 60 | mixed | Checks Appendix D and notices missing baseline values. Overgeneralizes the direction of transfer. |
| [QUfQ](https://openreview.net/forum?id=Gdm87rRjep&noteId=tkBwYOiDKY) | 70 | substantive | Elicits a revealing source-domain failure and explicitly updates the recommendation. Accepts a broad extrapolation from that failure. |
| [jG4W](https://openreview.net/forum?id=Gdm87rRjep&noteId=u62iUU5C7A) | 50 | mixed | Challenges novelty and evaluation scope but overlooks existing zero-shot results. |
| [34kz](https://openreview.net/forum?id=Gdm87rRjep&noteId=irgHivdYRq) | 80 | substantive | Responds to the actual LoRA experiment with a sharper interaction test and identifies a specific table error. The proposed matched searches remain undone. |

<!-- checked pages=1-19 reviews=all discussion=all -->
