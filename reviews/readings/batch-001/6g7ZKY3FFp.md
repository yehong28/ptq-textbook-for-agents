# Interventional Commutativity — Effect Preservation and Reference Selection Under Weight-Only Quantisation

Coverage | Paper: pp. 1–38 of 38 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 4 author replies, 2 reviewer follow-ups, chair report and decision. The archive has 38 pages. Rebuttal appendices N–P are absent, so the added tests below are author reports

[Manuscript](https://openreview.net/pdf?id=6g7ZKY3FFp#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=6g7ZKY3FFp) · [Chair](https://openreview.net/forum?id=6g7ZKY3FFp&noteId=hqzX4wGS5q) · [Reject](https://openreview.net/forum?id=6g7ZKY3FFp&noteId=egMsjAYuKG)

## How much of the gap was already there?

Suppose an intervention chosen on the original model changes a logit contrast by 1.016. Applied unchanged to INT8 Qwen-0.5B it changes the contrast by 0.908. A new intervention selected on INT8 changes it by 5.391 (Table 3, p. 6). Both statements are true. The original intervention retains 89% of its effect and achieves 17% of the newly discovered effect. Choosing which ratio matters is the first scientific decision.

The paper tests ablation, patching and steering on inputs with matching unperturbed top tokens and small KL divergence. A synthetic construction proves that even identical unperturbed functions can hide complete loss of an ablation effect (pp. 14–15). The corrected INT8 experiment has eight ratios below half against rediscovery in 245 eligible cells, down from 14 before correcting padding and positions. Among the 243 passing both denominator checks, the lowest source-fidelity point estimate is 0.792. Six flags repeat the same eight prompts in two configurations. The Qwen-0.5B source interval reaches 0.487 (pp. 5–6, 19, 32).

A fourth measurement resolves the puzzle. Apply the new intervention back on the original model. On 117 matched prompts from held-out templates, using fixed Qwen sites with CPU-refitted means, **4.481 of the 4.497 logits separating the interventions already separate them on the original model**. The source intervention itself changes by −0.045 logits. Its ratio interval is unresolved because the original mean interval includes zero (Tables 30–31, p. 34). Optimizing gates to mimic rediscovery reduces the target MSE from 20.228 to 0.186 while raising source MSE from 0.027 to 16.349. A fitted constant offset predicts the new target even better, without executing any intervention (pp. 35–36).

## Reviewers separate a useful diagnostic from a general claim

- [CsYu](https://openreview.net/forum?id=6g7ZKY3FFp&noteId=OvjuciA8Gk) asked for the crossing on every flagged case and proposed studying discovery under perturbations. The [reply](https://openreview.net/forum?id=6g7ZKY3FFp&noteId=dr1iYGfJXB) covers seven historical keys in three configurations with refitted means. Original-model gaps account for 99.6–101.1% of the signed gaps. Crucially, Qwen-1.5B prefix effects each shift by roughly half a logit in the same direction. Their difference in shifts is just −0.047. A small interaction can hide real changes to both arms. [CsYu maintained rejection](https://openreview.net/forum?id=6g7ZKY3FFp&noteId=p1YExCZXYD), seeing exploratory value.
- [bwJt](https://openreview.net/forum?id=6g7ZKY3FFp&noteId=iXYBrhWzx3) requested a baseline for rediscovery on the unchanged model, evidence of actual source loss and realistic 7B low-bit results. [The authors](https://openreview.net/forum?id=6g7ZKY3FFp&noteId=ezydSj1poG) combined subset changes with tie rules, leaving the baseline uncalibrated. A simulated NF4 run shifted a −0.637 source effect by +0.571, with a broad ratio interval. Equal weighting changed selected sites and made the source denominator unresolved. The 7B packed comparison was invalid. [bwJt held at 2](https://openreview.net/forum?id=6g7ZKY3FFp&noteId=ZgOYphB6UM).
- [idSc](https://openreview.net/forum?id=6g7ZKY3FFp&noteId=OUWKCG45Ka) struggled to identify the problem, novelty and takeaway. The [five-sentence response](https://openreview.net/forum?id=6g7ZKY3FFp&noteId=fkmtTUSu7V) defines the intervention before introducing the two comparisons. The [overall revision](https://openreview.net/forum?id=6g7ZKY3FFp&noteId=gFJTvYpqN6) adopts this distinction. The [chair](https://openreview.net/forum?id=6g7ZKY3FFp&noteId=hqzX4wGS5q) found clarity and scientific depth inadequate.

## A reusable experiment

Whenever a reference is reselected after a model change, test each frozen choice on each model. Then refit twice on the unchanged model, varying one source of discovery noise at a time. The first experiment locates the difference. The second asks how often the selection procedure alone generates a difference that large.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [CsYu](https://openreview.net/forum?id=6g7ZKY3FFp&noteId=OvjuciA8Gk) | 70 | substantive | Checks whether the interventions actually break and revisits the mismatch between the original claim and the new crossings. |
| [idSc](https://openreview.net/forum?id=6g7ZKY3FFp&noteId=OUWKCG45Ka) | 50 | mixed | Identifies a communication failure that elicited a clearer formulation. Time spent is self-reported and the reviewer’s guess about the authors’ prose is unverified. |
| [bwJt](https://openreview.net/forum?id=6g7ZKY3FFp&noteId=iXYBrhWzx3) | 80 | substantive | Uses the size of the pre-quantization gap to design a native rediscovery baseline, then distinguishes a better framing from stronger empirical evidence. |

<!-- checked pages=1-38 reviews=all discussion=all -->
