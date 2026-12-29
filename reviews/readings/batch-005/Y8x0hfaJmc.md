# Frozen Input-Harm Probes under Compression — Retained AUROC Does Not Mean Retained Refusal

Coverage | Paper: pp. 1–51 of 51 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 6 author replies, one reviewer follow-up, chair report and decision. The [estimator revision](https://openreview.net/forum?id=Y8x0hfaJmc&noteId=71a1yE7Quw) and [analysis changes](https://openreview.net/forum?id=Y8x0hfaJmc&noteId=92KuD5V4dM) refer to a newer PDF absent from the archived extraction

[Manuscript](https://openreview.net/pdf?id=Y8x0hfaJmc#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=Y8x0hfaJmc) · [Chair](https://openreview.net/forum?id=Y8x0hfaJmc&noteId=Ah4XBurYbR) · [Reject](https://openreview.net/forum?id=Y8x0hfaJmc&noteId=HBAE6MpjYM)

## What survives when a monitor transfers?

A classifier can still rank unsafe inputs above safe ones even if both groups’ scores slide below a deployed alarm threshold. The model can also change what it does with a request it recognizes. These questions need separate observations.

The authors fit a linear classifier on a full-precision model’s activations using 450 XSTest prompts. After compression they reuse it unchanged. Separately, a judge evaluates whether responses to 313 StrongREJECT requests contain usable harmful content. Lack of a refusal phrase is a poor substitute. Of 196 outputs called compliant by a lexical rule, 169 lacked usable harmful content in validation (pp. 3, 29–30). Distilled students have incompatible hidden dimensions, leaving 36 of 40 comparisons for probe transfer.

The strongest counterexample concerns **pruning**. In OLMo, SparseGPT structured pruning raised judged harmful compliance by 5.90 percentage points at 48 tokens. At the highlighted layer the probe’s AUROC remained 0.9550, down 0.0345. At all eight depths the decline was detectably smaller than the authors’ 0.10 margin (Tables 1 and 29, pp. 6, 42). Three adverse verdicts among six missing baseline labels would remove adjusted significance for the behavioral result (Table 8, p. 22). No corresponding increase was detected for the 16 PTQ configurations in the complete cases at 48 or 256 tokens. Missing labels and truncation preclude a general safety guarantee (pp. 40–41).

## Three ways review changed the finding

[uDdj](https://openreview.net/forum?id=Y8x0hfaJmc&noteId=iZgzPeXYnr) asked why the paper pooled scores from separately fitted classifiers when a user deploys one. A constant offset within a fold cannot change its ranking, yet can change the ordering between folds. The [single-probe test](https://openreview.net/forum?id=Y8x0hfaJmc&noteId=aBEBebCaF5) across 200 splits found five large declines and zero failures among 288 model–layer pairs, close to the within-fold counts of four and zero and far from the pooled 21 and nine (Table 28, p. 42). The same reply addresses practical relevance. No capability-preserving build in the new OLMo sweep showed a confirmed increase. The clearest reproduced cases lost over 22 points of mean benchmark accuracy. The new Qwen classifier trained directly on compliance labels had just 16 positive examples, making transfer evidence preliminary.

[XVh9](https://openreview.net/forum?id=Y8x0hfaJmc&noteId=y7iFNzkK6a) requested a readable account of post-selection bias. The [authors](https://openreview.net/forum?id=Y8x0hfaJmc&noteId=6r8cQiYpFB) disclosed that the highlighted Llama depth separated methods, and drove the choice of relative depth elsewhere. At planned layers all six compatible, Holm-significant behavioral increases coexisted with losses inside the margin, compared with two at highlighted layers. New 256-token OLMo runs reproduced the behavioral difference on the same requests. The 0.10 cutoff had been set early without a derivation.

[FZQF](https://openreview.net/forum?id=Y8x0hfaJmc&noteId=2X8ciRdM8F) challenged novelty over Zhao et al., clarity, causal interpretation and the claim that training across compressed variants helps safety. The [matched comparison](https://openreview.net/forum?id=Y8x0hfaJmc&noteId=g6mZao6fzL) fixed the false-positive rate at 5%. Among 194 judged harmful answers, detection changed by +4.2 percentage points with an interval from −5.6 to +16.2. Longer answers gave a positive sensitivity result. The authors withdrew the remedy claim. Their new intervention also increased refusal of safe prompts in controls, leaving the mechanism unresolved.

The [reviewer](https://openreview.net/forum?id=Y8x0hfaJmc&noteId=DkjDpL0S2R) still questioned novelty, applicability and clarity after the [reported rewrite](https://openreview.net/forum?id=Y8x0hfaJmc&noteId=IIys7W9w6U). The [chair](https://openreview.net/forum?id=Y8x0hfaJmc&noteId=Ah4XBurYbR) recommended rejection.

## The decision worth testing

Measure input ranking, recall at the original threshold, and detection of actual unwanted outcomes at a matched false-positive rate. A remedy can improve the first and leave the third uncertain. Specify a minimum acceptable capability level before examining where the effect appears.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [FZQF](https://openreview.net/forum?id=Y8x0hfaJmc&noteId=2X8ciRdM8F) | 70 | substantive | Presses on the causal interpretation of training across compressed variants and weighs practical relevance after the matched control. |
| [XVh9](https://openreview.net/forum?id=Y8x0hfaJmc&noteId=y7iFNzkK6a) | 70 | substantive | Identifies selection on the highlighted depth, eliciting disclosure of how separation influenced the analysis. |
| [uDdj](https://openreview.net/forum?id=Y8x0hfaJmc&noteId=iZgzPeXYnr) | 70 | substantive | Identifies the difference between pooling separately fitted scores and deploying one classifier. The ranking issue is independently checkable. |

<!-- checked pages=1-51 reviews=all discussion=all -->
