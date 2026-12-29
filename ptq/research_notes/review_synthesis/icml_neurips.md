# Where a promising quantizer stops working

[ICML cases](../../../output/negative-results.html#icml) · [NeurIPS cases](../../../output/negative-results.html#neurips) · [All cases by chapter](../../textbook/negative-results.md) · Candidate titles (workspace file `ptq/research_notes/review_synthesis/icml_neurips_titles.csv`)

The follow-up investigation (workspace file `data/quant_conferences/README.md`) covers all 467 candidates and two separately sourced papers. The [searchable library](../../../data/quant_conferences/index.html) links each note to the PDF, extracted text and pages checked. These are selected-section checks. The textbook cases below remain a narrower selection.

## Three experiments worth running

**1. Does the learned rotation travel to the larger model?** [ResQ, ICML 2025, Tables 1 and 9](https://proceedings.mlr.press/v267/saxena25b.html) reports that SpinQuant beats QuaRot on all three reported metrics at 8B and loses all three at 70B in Llama 3. The zero-shot MMLU difference changes from +3.0 to −5.9 points. The reported cost ratio at 8B is 101/17 ≈ 5.9 in GPU-minutes. The paper gives no matching 70B timing.

Use the same calibration draws, weight solver, clipping policy, cache format and evaluation inputs for fixed and learned rotations. Keep the trained checkpoint and a fixed control after the same quantization pass. First measure whether the learned transformation reduces error on held-out activations. If it does, compare the two models on exactly the same questions and count paired gains and losses. That separates learning a useful transformation from having that transformation improve the task. Reproduce the small result before spending the larger budget.

**2. Can cache compression preserve the one fact a later question needs?** At 8K, [Inference-Time Hyper-Scaling, NeurIPS 2025, Table 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/0d781fa5f639bf2caf728a68e9678362-Paper-Conference.pdf#page=20) gives fourfold delayed eviction a 16-point gain on variable tracking and an 85-point loss on exact retrieval against an uncompressed model. [KVLoRA, Tables 3–4](https://openreview.net/pdf?id=FYmK6zNgGt), a rejected ICLR 2027 submission, reports a similar disconnect between recovered perplexity and retrieval. Eviction and low-precision storage are different interventions. They share an evaluation problem.

Pair every lookup with a prompt that repeatedly updates the same value. Match the distractors, distance to the query and total tokens. Sweep compression at fixed length before moving beyond the training window. For a quantized cache, test high-precision keys and high-precision values separately. For eviction, record whether the support token survived. This tells us whether to spend the next run on representation, retention or the retrieval loss.

**3. When do extra choices hurt expert allocation?** [GEMQ, ICML 2026, Tables 17–18](https://proceedings.mlr.press/v306/deng26t.html) makes the feasible set larger at a fixed budget. Every reported expansion improves the objective and hurts both WikiText-2 and seven-task accuracy. Extra memory makes it practical to cache competing experts and replay the same routes.

Cross the original and expanded bit menus with a common per-layer requirement of at least one expert at three bits or above and another at two bits or above. Keep the total cost and router updates fixed. Record the mass of routes where every selected expert gets at most one bit. If coverage predicts quality across held-out corpora, compare the constraint against spending the same time on additional calibration. Tables 17 and 18 do not report this cross. The paper describes the calibration distribution differently in the main text and appendix. The comparison here makes no assumption about which corpus was held out.

## Evidence and scope

The initial expansion covered [ICML proceedings](https://proceedings.mlr.press/v306/) from 2018 through 2026 and [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/vol38-main-conference) from 2018 through 2025. The NeurIPS 2026 annual index was unavailable during the search. Both 2025 NeurIPS index pages were included, covering the main conference and Creative AI. Later searches added two EMNLP examples.

| Year | ICML titles | Candidates | NeurIPS titles | Candidates |
| --- | ---: | ---: | ---: | ---: |
| 2018 | 621 | 1 | 1,009 | 6 |
| 2019 | 773 | 5 | 1,428 | 13 |
| 2020 | 1,084 | 12 | 1,898 | 13 |
| 2021 | 1,183 | 14 | 2,334 | 10 |
| 2022 | 1,233 | 14 | 2,834 | 19 |
| 2023 | 1,828 | 14 | 3,540 | 31 |
| 2024 | 2,610 | 34 | 4,493 | 41 |
| 2025 | 3,330 | 56 | 5,887 | 70 |
| 2026 | 6,552 | 114 | — | — |
| **Total** | **19,214** | **264** | **23,423** | **203** |

The title screen (workspace file `ptq/research_notes/review_synthesis/screen_proceedings.py`) checks broad terms for quantization, rounding, cache compression and low precision, plus named methods. Its 467 matches include unrelated subjects. Targeted reading also found papers that the screen missed, including [PV-Tuning](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=32). The initial pass covered selected full texts. The later pass checked passages from every candidate and flagged 230 of the 467 for further attention, including work outside language modeling. Run `python screen_proceedings.py candidates.csv` from this folder to repeat the screen against the live indexes. It uses the Python standard library. The frozen CSV records the search snapshot.

A case qualifies when the comparison changes a decision about a method, budget, scale or evaluation. An isolated component result belongs only if it exposes a consequential interaction, such as a gain disappearing under a stronger control. The units are cases. GEMQ contributes two different questions. Several apparent wins come from small or correlated samples. None of these counts estimates a population failure rate.

### Publication status

The ICML and NeurIPS textbook filters use published papers. Both venues have allowed authors of rejected submissions to opt into public reviews, as described in the [ICML 2025 FAQ](https://icml.cc/Conferences/2025/PeerReviewFAQ) and [NeurIPS 2025 call](https://neurips.cc/Conferences/2025/CallForPapers). The public sample is selective. A separate check of [Paper Copilot metadata](https://github.com/papercopilot/paperlists) for accessible 2024–26 lists yielded seven possible rejections under a narrower title search. OpenReview denied the direct status checks. The [dimension-expansion example](https://arxiv.org/pdf/2504.13989#page=8) therefore appears as a preprint only. Its [candidate forum](https://openreview.net/forum?id=3Wrv6Zay74) has no decision attributed here.

The textbook's ICLR cases use the existing [comparison notes](negative_directions.md) and [whole-method studies](quantization_setbacks.md), which link archived decision identifiers alongside manuscript and author-response evidence. A later manuscript can differ from a reviewed version. The cases describe reported experiments. They make no inference about why authors chose a framing, whether they used writing tools or which single result determined a decision.

### Checks on the arithmetic

- [QEP, Tables 1 and 2](https://proceedings.neurips.cc/paper_files/paper/2025/file/df2034a516cbd617a96492cc476276c9-Paper-Conference.pdf#page=8). Pair each corrected row with its uncorrected row at fixed method, model and precision. At INT2 the numbers of perplexity wins are 3, 3, 2 and 5 for RTN, GPTQ, AWQ and QuIP. The corresponding three-task wins are 1, 3, 2 and 5. The four-bit aggregate is 20 perplexity wins and 14 task wins.
- [LoTA-QAF, Table 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/9a16935bf54c4af233e25d998b7f4a2c-Paper-Conference.pdf#page=7). Across four models and three bit widths, compare only with the GPTQ plus 16-bit LoRA row. The strict win counts are 12 for MMLU, 1 for GSM8K, 1 for SQL and 0 for ViGGO. MMLU is measured after a different fine-tuning task.
- [PV-Tuning, Table 2](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=9) gives 50.66% for the 1.02-bit Llama-2-7B entry. Table 10 prints 25.85, 57.58, 40.88, 68.99 and 57.77, which give 50.214%. The textbook uses the latter table for its matched comparison. Either mean leaves the ordering intact.
