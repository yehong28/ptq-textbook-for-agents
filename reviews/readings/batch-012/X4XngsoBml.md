# Anosognosia in LLMs — Probing Self-Awareness of Quantized Computational Substrate

Coverage | Paper: pp. 1–33, all extracted text including references and appendices. Several figure labels interleave in extraction. New experiments are read from replies | Reviews: 3/3 | Discussion: 22/22 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · X4XngsoBml](https://openreview.net/pdf?id=X4XngsoBml) · [Reject](https://openreview.net/forum?id=X4XngsoBml&noteId=D2lddSPw4y)

## What does the model know that an observer could not?

The authors turn a slippery question into a concrete intervention. They keep prompts fixed and change the bit width of the weights answering them. [§2 and Appendix B, pp. 3–4 and 17–21](https://openreview.net/pdf?id=X4XngsoBml#page=3) test three diagnoses across four models, option permutations and 240 prompts per diagnosis. Adding a previous answer from the same checkpoint gives little consistent improvement. The intervention supplies an exact label for the weights. Its effect on capability varies by model, algorithm and task [Tables 2–3, p. 18](https://openreview.net/pdf?id=X4XngsoBml#page=18).

Three experiments ask increasingly different questions.

- [Figures 3–4 and Appendix C](https://openreview.net/pdf?id=X4XngsoBml#page=5) contrast probing activations for identical prompts with re-encoding generated texts in the 16-bit model. Last-prompt-token vectors become almost perfectly separable after a quantized layer, even normalized. Mean response vectors are weak. Splitting by prompt [Table 7](https://openreview.net/pdf?id=X4XngsoBml#page=22) keeps the three versions of a prompt together but leaves the very same checkpoints on both sides.
- [Figures 5 and 18](https://openreview.net/pdf?id=X4XngsoBml#page=6) compare source identification from one, two or three texts after training. The reported >85% result belongs to **finding the four-bit text in the three-way set**. On Qwen3-32B that row is 87.9%, versus about 59% in its four-bit pair comparisons. Failed and all-identical triples were removed [p. 27](https://openreview.net/pdf?id=X4XngsoBml#page=27). Single-text detection is weak under these conditions. Global absence of signal would be too strong.
- [Eq. 3, p. 7](https://openreview.net/pdf?id=X4XngsoBml#page=7) uses one shared adapter across frozen 16/8/4-bit variants with identical text from the 16-bit model. Training on three identical backbones stays at chance for the two controls [pp. 29–30](https://openreview.net/pdf?id=X4XngsoBml#page=30). Performance on unseen templates approaches perfection with GPTQ group size 128, then breaks under changes of quantizer or grouping [Figure 8](https://openreview.net/pdf?id=X4XngsoBml#page=8). Held-out wording barely tests transfer to new interventions.

## Why one reviewer moved and another held

[CAy9](https://openreview.net/forum?id=X4XngsoBml&noteId=yq0y6JDoJo) asked whether separability tracks damage and whether predicting bit width measures monitoring. [Reply 1](https://openreview.net/forum?id=X4XngsoBml&noteId=Gfcg2yQs62) adds Gaussian weight noise. A probe identifies specific perturbed models yet falls to chance on an unseen noise seed. Distances from full precision correlate with accuracy drops on MMLU-Pro at 0.84–1.00 across the four reported correlations, versus 0.14–0.94 on BBH. [Reply 2](https://openreview.net/forum?id=X4XngsoBml&noteId=y32pRzw1UV) adds degradation questions and conditional confidence changes. Gemma confidence falls from 0.73 to 0.47 on newly wrong answers. The always-wrong row has an arithmetic error, 0.63 to 0.55 gives −0.08, not the printed −0.81. Grouped confidence movements alone do not measure calibrated prediction of loss. [CAy9 explicitly raised to weak accept](https://openreview.net/forum?id=X4XngsoBml&noteId=WvSBB7jGRc) for the seed control, correlations and direct task despite residual doubts. [The authors](https://openreview.net/forum?id=X4XngsoBml&noteId=lkeRUr2NYA) then favored an elicitation explanation.

[Xn49](https://openreview.net/forum?id=X4XngsoBml&noteId=VollfdZB4G) liked the train/test intervention split but questioned breadth and impact. The replies defend [persistent weight changes](https://openreview.net/forum?id=X4XngsoBml&noteId=cgXwluP1GP), add [noise and Qwen scaling](https://openreview.net/forum?id=X4XngsoBml&noteId=XFdufM4b3p) and propose [safety applications](https://openreview.net/forum?id=X4XngsoBml&noteId=DhC0h8H5qo). [The reviewer maintained the rating](https://openreview.net/forum?id=X4XngsoBml&noteId=9QZSS8VF60) because the practical consequence still lacked a demonstration. [The last reply](https://openreview.net/forum?id=X4XngsoBml&noteId=Z7pgD7m5N6) acknowledged that gap.

[w5Hp](https://openreview.net/forum?id=X4XngsoBml&noteId=tl3DCpKoZA) asked for larger models, other perturbations, quality-matched examples and reconciliation with previous work. The authors supplied [noise](https://openreview.net/forum?id=X4XngsoBml&noteId=qwIgMe71jc), [4B and 14B variants and all-wrong triples](https://openreview.net/forum?id=X4XngsoBml&noteId=8aP1aQNgwE) and distinguished [transient activation signatures and few-shot answer bias](https://openreview.net/forum?id=X4XngsoBml&noteId=WQ62oixz4s). All-wrong triples retain 89.7% four-bit setwise accuracy versus 90.9% mixed. Matching correctness leaves style, length and severity free. Larger than 32B remains untested. No reviewer response followed the [revision summary](https://openreview.net/forum?id=X4XngsoBml&noteId=YkNW7gUzkF) and reminders.

## A stronger test

The [chair](https://openreview.net/forum?id=X4XngsoBml&noteId=y8oxczW5ZX) turned the authors’ elicitation explanation back on the claim. What would even a positive result establish? Give the affected model and a separate observer identical public evidence. Ask both to predict a decline in task accuracy, score paired calibration and accuracy, and hold out perturbation realizations. A reproducible advantage for the affected model would support privileged access. A tie would bound the incremental information elicited by this protocol. A failed self-report alone cannot distinguish inaccessible information from a poor question.

Additional thread records · [Authors 13](https://openreview.net/forum?id=X4XngsoBml&noteId=lrGwCGVesl) · [Authors 14](https://openreview.net/forum?id=X4XngsoBml&noteId=MfIlqI9Ys8) · [Authors 15](https://openreview.net/forum?id=X4XngsoBml&noteId=jlEqvYGo2Z) · [Area Chair G7EZ 16](https://openreview.net/forum?id=X4XngsoBml&noteId=X2agatakxJ) · [Area Chair G7EZ 17](https://openreview.net/forum?id=X4XngsoBml&noteId=8q4K2pmbid) · [Area Chair G7EZ 18](https://openreview.net/forum?id=X4XngsoBml&noteId=aoUT1iAtaz) · [Authors 21](https://openreview.net/forum?id=X4XngsoBml&noteId=0Fl8EUBUcn) · [Authors 22](https://openreview.net/forum?id=X4XngsoBml&noteId=2HSsrTv8Bp) · [Authors 25](https://openreview.net/forum?id=X4XngsoBml&noteId=51nyQPTkuC)

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [Xn49](https://openreview.net/forum?id=X4XngsoBml&noteId=VollfdZB4G) | 60 | substantive | Revisits the practical consequences of detecting a perturbation after the new noise and model tests. |
| [CAy9](https://openreview.net/forum?id=X4XngsoBml&noteId=yq0y6JDoJo) | 70 | substantive | Distinguishes identifying bit width from monitoring actual damage and revises the rating while preserving that scope concern. |
| [w5Hp](https://openreview.net/forum?id=X4XngsoBml&noteId=tl3DCpKoZA) | 60 | substantive | Requests examples matched in quality across perturbations and reconciliation with prior findings. No independent probe. |

<!-- checked pages=1-33 reviews=all discussion=all -->
