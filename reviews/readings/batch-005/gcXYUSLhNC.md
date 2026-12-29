# SparseDiag — State-Dependent Diagnosis and Repair for Low-Bit Large Language Models

Coverage | Paper: pp. 1–13 of 13 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: chair report and decision. The chair reports no rebuttal. No reviewer updates.

[Manuscript](https://openreview.net/pdf?id=gcXYUSLhNC#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=gcXYUSLhNC) · [Chair](https://openreview.net/forum?id=gcXYUSLhNC&noteId=wOeOYys5CK) · [Reject](https://openreview.net/forum?id=gcXYUSLhNC&noteId=Hb3ZbLA4Q8)

## Can the best action stay the same as the model changes?

Suppose a layer suffers severe damage from quantization. A constrained update to its clipping parameters might repair almost none of that damage. Conversely, a less sensitive layer could offer an easy improvement. SparseDiag formalizes the value of a specified update at the current checkpoint on given data (p. 4, Eq. 1). Figure 2 (pp. 3–4) fixes a probe of 32 reconstruction updates and finds 22, 11 and 6 eligible layers out of 32 at three Llama-3-8B checkpoints. The observation motivates asking the question again after repair. It leaves open whether the answer that determines the **next action** changes. Even a sequence of shrinking eligible sets can preserve the same order of the best candidates.

Each candidate starts from the same restored checkpoint. The method updates one layer’s existing trainable parameters and checks whether whole-model negative log likelihood improves on both ranking and acceptance samples. After ranking the eligible candidates it resets the checkpoint and trains the winner afresh, possibly switching from reconstruction to cross-entropy. It accepts a gain on the acceptance set and rescans, or stops (pp. 4–6, Eqs. 2–8 and Algorithm 1). This separates what the probe optimizes, how it is judged and how the repair is trained.

## Where the comparison changes the answer

[9sS4](https://openreview.net/forum?id=gcXYUSLhNC&noteId=6qfjld0ldx) valued restoration as an experimental control. Table 1 (p. 7) shows substantial room after SliderQuant. Qwen3-8B with cross-entropy throughout improves WikiText-2/C4 perplexity from 10.4845/14.1249 to 8.2824/12.8742. Yet [Kx2E](https://openreview.net/forum?id=gcXYUSLhNC&noteId=3W8x7Ki9cT) points to the same-start full-model continuation on p. 8, which reaches 7.5657/12.6237. On Llama-3-8B, full continuation wins on WikiText-2 and hurts C4 where selective updates help. The latter suggests a possible cross-domain advantage. Neither comparison controls total work. Kx2E also asks how stable eligibility is on repeat probes **without changing the checkpoint**. That would give a noise floor for interpreting the observed changes.

[F1Ea](https://openreview.net/forum?id=gcXYUSLhNC&noteId=STfaP4AqyC) sees a familiar greedy validation procedure until a comparison isolates repeated scanning. One W2A16 example (p. 8) and perplexity alone leave bitwidth and task transfer open. [65tK](https://openreview.net/forum?id=gcXYUSLhNC&noteId=xnTihTIfLy) separates two experiments. Hold the number of repair updates fixed and compare repeated scanning against one initial ranking and random or cyclic repair. Then hold total GPU time fixed, including discarded candidates and full-model scoring. The first tests the quality of a choice. The second tests whether one could spend the search cost better elsewhere. Both 65tK and 9sS4 identify missing training settings and costs. The 32-step probe in Figure 2 cannot safely fill the gaps in Table 1.

## When confirmation becomes part of selection

Of 128 sequences, 96 train candidates and 16 each rank and confirm them. Confirmation affects every candidate’s eligibility across rounds. Section 4.3 (p. 8) shows the consequence worth measuring. After 100 full-model cross-entropy updates, three further accepted repairs collectively worsen **both** untouched test corpora on both models. This demonstrates a failure of transfer without implying test leakage. Repeat the search across fresh calibration pools and measure each accepted update on an independent audit split. Track the failure rate alongside final quality as the acceptance margin rises. The [chair](https://openreview.net/forum?id=gcXYUSLhNC&noteId=wOeOYys5CK) reports no rebuttal and cites the missing controls, cost and selection reliability in recommending rejection.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [9sS4](https://openreview.net/forum?id=gcXYUSLhNC&noteId=6qfjld0ldx) | 70 | substantive | Distinguishes changes in eligible layers from benefits of rescanning and fixes both the starting checkpoint and repair objective. |
| [Kx2E](https://openreview.net/forum?id=gcXYUSLhNC&noteId=3W8x7Ki9cT) | 70 | substantive | Checks same-start continuation across two corpora and distinguishes repair count from total work. |
| [F1Ea](https://openreview.net/forum?id=gcXYUSLhNC&noteId=STfaP4AqyC) | 60 | substantive | Requests a fixed-cost comparison with ordinary selection. The novelty assessment is more general. |
| [65tK](https://openreview.net/forum?id=gcXYUSLhNC&noteId=xnTihTIfLy) | 70 | substantive | Identifies two different budgets and explains why a shrinking eligible set alone cannot validate the policy. |

<!-- checked pages=1-13 reviews=all discussion=all -->
