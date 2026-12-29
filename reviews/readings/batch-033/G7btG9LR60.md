# PrefLUT — Reusable and Refinable Personalized Color Editing from Pairwise Preferences

Coverage | Paper: pp. 1–31 of 31 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 3 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=G7btG9LR60#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=G7btG9LR60) · [Chair](https://openreview.net/forum?id=G7btG9LR60&noteId=Li0k86Qs6W) · [Reject](https://openreview.net/forum?id=G7btG9LR60&noteId=kUaa6zHG7F)

## Is the right user better than a good default?

Two photographers might prefer different versions of the same picture. PrefLUT encodes their ordered choices, aggregates the pairs without regard to list order and predicts a fresh color lookup table (LUT) and edit strength for each photograph. Editing uses a cached profile. Refinement reprocesses retained reference pairs, so the advertised 260 bytes measure the quantized profile needed to edit an image, excluding the history needed to update it (pp. 3–5, 13, 21). The aggregator and prediction heads train jointly through a frozen decoder (pp. 17–18).

The most portable contribution is the set of interventions on pp. 5–6 and 22–24. Change the user, reverse choices, break pairings, substitute a population profile or supply a different query to the predictor while applying the transform to the original. Table 2 reports gains on all four quality scores for each test. In two of three additional episodes only three scores pass the wrong-user test individually, though the pooled results pass (pp. 24–25). The paired bootstrap resamples users. It cannot undo checkpoint selection on the same 50 validation users and episode. PrefLUT trained for 100 personalization epochs with selection while the adaptations used ten and the final checkpoint (pp. 18, 28).

## What the new tests changed

[8HM3](https://openreview.net/forum?id=G7btG9LR60&noteId=lX8f1aOifn) challenges the simulated feedback loop, direct training against the wrong-user control and lack of simple defaults or unseen experts. The [reply](https://openreview.net/forum?id=G7btG9LR60&noteId=LlNtuVhRfF) reports passing even after removing that loss throughout training, unlike the short continuation ablation on p. 27. It reports beating fixed LUTs and average color adjustments. Ten participants supplied 600 judgments across five comparisons. Manually updated profiles won 74.2% against initial profiles, with 23.3% ties. Against StarEnhancer, PrefLUT won 45%, lost 35% and tied 20%. Repeated judgments do not create 600 independent users. On held-out FiveK experts, correct profiles beat wrong and reversed profiles on average, yet the training-expert mean slightly surpassed correct profiles in average fidelity.

[rNmj](https://openreview.net/forum?id=G7btG9LR60&noteId=lPHnNLgOXU) notes identical colors on sky and clothing must receive identical global adjustments. The reviewer also distinguishes inference caching from independent learning stages and asks for reference-set stability. The [authors](https://openreview.net/forum?id=G7btG9LR60&noteId=EE2D3DHUUF) acknowledge joint learning and report higher quality than five spatial backends sharing the frozen profile interface. This leaves the difficult localized subset open. Changing reference sets within a person moves outputs less than switching users (mean ΔE00 of 0.392 versus 0.851). A stable difference can still be unwanted.

[SipR](https://openreview.net/forum?id=G7btG9LR60&noteId=ALfrInwjN5) asks whether UPE could also rebuild its embeddings and whether subtle improvements are visible. The [reply](https://openreview.net/forum?id=G7btG9LR60&noteId=TOqLRwxGcK) reports better feedback accumulation, gains against two fixed D-LUT variants and 1.210 versus 14.071 ms with both embeddings cached. This comparison matters because Table 1 combines FP32 quality with a separate int8-profile timing checkpoint, and the UPE timing implementation differs from its evaluated model (pp. 19, 21).

## What survives

The [chair](https://openreview.net/forum?id=G7btG9LR60&noteId=Li0k86Qs6W) credits the additional tests but sees limited evidence for a new learning mechanism and broad transfer. The [decision](https://openreview.net/forum?id=G7btG9LR60&noteId=kUaa6zHG7F) is rejection. Beating a wrong user tests whether mismatched information hurts. Beating a well-chosen shared default tests whether collecting individual feedback pays. The held-out experts show these answers can differ.

The added tables and participant study are rebuttal reports. The extracted Appendix G is the original limitations section (p. 28). The authors disclose AI assistance with writing and figure layout code (p. 10).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [8HM3](https://openreview.net/forum?id=G7btG9LR60&noteId=lX8f1aOifn) | 70 | substantive | Separates offline replay from choices made after model suggestions and asks for unseen experts. That test reveals the advantage of the shared default, though the response gives no exact margin. |
| [rNmj](https://openreview.net/forum?id=G7btG9LR60&noteId=lPHnNLgOXU) | 70 | substantive | Reconstructs the actual training path from Appendix C.1 and proposes swapping spatial backends under a fixed profile. The frequency of edits requiring locality remains unmeasured. |
| [SipR](https://openreview.net/forum?id=G7btG9LR60&noteId=ALfrInwjN5) | 60 | substantive | Connects an existing embedding’s ability to absorb new references with the novelty claim and asks for observer judgments. The response measures personal preferences rather than third-party matching. |

<!-- checked pages=1-31 reviews=all discussion=all -->
