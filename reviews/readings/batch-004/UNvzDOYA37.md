# Edit the Model You Deploy — Quantization Weakens Knowledge Edits Through Their Conditioning

Coverage | Paper: pp. 1–77 of 77 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision. No archived author replies or follow-ups

[Manuscript](https://openreview.net/pdf?id=UNvzDOYA37#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=UNvzDOYA37) · [Chair](https://openreview.net/forum?id=UNvzDOYA37&noteId=3vVTL9j2An) · [Reject](https://openreview.net/forum?id=UNvzDOYA37&noteId=jYwSr8EVEK)

## Where did the edit go?

The authors ask why a factual rewrite made in full precision can weaken after quantization. A change smaller than a rounding step seems easy to erase. Yet a tiny displacement still pushes some weights across a boundary. On a common unclipped grid with equally spaced levels and uniformly distributed within-bin positions independent of that displacement, the expected jump exactly equals the intended change (Lemma 1, p. 3). This predicts the mean over positions. Predicting error in the edited output requires additional assumptions about correlations.

The strongest evidence comes from changing which layers get rounded. Single-layer MEMIT on Llama-3.2-3B starts with a 13.73-nat mean log-probability advantage for the new answer over the original. At symmetric INT3, quantizing just the edited matrix costs 0.05 nats, quantizing the rest costs 6.72 and doing both costs 6.75 (Table 11, p. 29). The rest includes layers supplying the activation that triggers the edit, called its key, and layers turning the resulting value into an answer. Their individual losses overlap (Tables 24–26, pp. 44–46). Quantization-aware editing (QAE) recomputes the key and optimizes the target value with those surrounding layers quantized.

## Three readings of the same result

[jpvy](https://openreview.net/forum?id=UNvzDOYA37&noteId=4Ax8vpSfG1) credits this localization and asks what it buys. With simulated group-128 GPTQ and AWQ at four bits, only three of 800 edit–quantizer pairs lose the answer preference. All eight intervals for paraphrase recovery include zero (Tables 1 and 21, pp. 6 and 42). At symmetric INT3, QAE recovers 93% of Llama-3.2-3B’s rewrite margin loss and 72% on held-out paraphrases. Yet neither judge resolves a gain on free continuations in 200 probes. Both find a gain on GPT-2-XL (pp. 8, 42, 74). The custom implementations retain downstream calibration from the unedited checkpoint. Released engines, full recalibration and native chat prompts remain material tests.

[GBFx](https://openreview.net/forum?id=UNvzDOYA37&noteId=TOBvgMIeef) asks if the problem is ordinary confidence loss exaggerated by unusual editing settings. With starting margins restricted to 6–12 nats and adjusted for remaining mean differences, natural facts lose 33–69% as much as edits when only the surrounding layers are quantized at INT3 on four models (pp. 47–48). This is an unpaired comparison. The authors’ reimplementations using released multilayer bands and regularization still localize most damage outside the edited matrices (pp. 64–67). Standard early stopping could leave weaker edits closer to a decision boundary. Its four-bit failure rate remains open. The measured tendency of the displaced key to move against its original direction also lacks a causal explanation (pp. 68–70). The full precision-transfer grid tests the key-only fix, leaving transfer of QAE across quantizers unresolved (pp. 59–60).

[nWGe](https://openreview.net/forum?id=UNvzDOYA37&noteId=gpKKEYyCLw) struggles with notation, novelty and the phase assumption for binary or ternary weights. The paper’s useful prediction concerns the size of each loss. Its evidence at three and four bits gives no universal guarantee at lower precision. A particularly revealing exception appears in Appendix J. For released BF16 unlearning checkpoints, small stored changes concentrate near zero, far from a rounding boundary. At the lowest learning rate INT4 delivers only 5–29% of the update along its original direction on seven of eight methods (pp. 49–52). Check positions **among the weights that actually change**.

## What to carry forward

The [chair](https://openreview.net/forum?id=UNvzDOYA37&noteId=3vVTL9j2An) records no rebuttal and the [decision](https://openreview.net/forum?id=UNvzDOYA37&noteId=jYwSr8EVEK) is rejection. Preserve the causal isolation and separate the practical claim. Vary initial margin through the editing stopping rule, then compare matched facts under actual serving conditions. Track both free answers and errors on neighboring facts. On already damaged symmetric INT3 Qwen, efficacy rises from 0.49 to 0.96 while neighborhood accuracy falls from 0.52 to 0.10 (p. 42). A successful rewrite can be a model answering too many questions the same way.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [jpvy](https://openreview.net/forum?id=UNvzDOYA37&noteId=4Ax8vpSfG1) | 70 | substantive | Puts the margin result against three lost preferences in 800 and checks the eight paraphrase intervals. Separates practical failure from continuous change. |
| [GBFx](https://openreview.net/forum?id=UNvzDOYA37&noteId=TOBvgMIeef) | 70 | substantive | Suggests ordinary confidence loss and atypical stopping as rivals to an editing-specific mechanism. A matched margin can test the distinction. |
| [nWGe](https://openreview.net/forum?id=UNvzDOYA37&noteId=gpKKEYyCLw) | 50 | mixed | The binary and ternary extension raises a real scope question. Most of the critique concerns clarity and gives limited evidence of independent technical checking. |

<!-- checked pages=1-77 reviews=all discussion=all -->
