# Second search of PTQ papers

This batch adds **54 distinct arXiv records** to the [96 source papers](../../../inbox/source-index.csv) and [first 50 additions](../README.md). The 96 include two manual notes, [QuIP](../../../papers/2307.13304-quip.md) and [GPTQ geometry](../../../papers/2507.18553-gptq-babai.md), beyond the 94 source-index rows. The combined inventory reaches **200 distinct IDs**. A paper, its revisions and an overlapping review count once.

All 54 entries here are **title and abstract screens**, checked on 26 December 2026 UTC. They describe the authors’ claims and suggest follow-up tests. The screening does not establish method details, measured speed, replication or conference status. The [review cross-checks](../../reviews/reconciled.csv) have separate coverage, often of earlier versions.

## Seven comparisons worth reading next

| Question | Primary leads | What to hold fixed or measure |
|---|---|---|
| Does calibration sensitivity disappear in newer models? | [Williams and Aletras](https://arxiv.org/abs/2311.09755v2), [Calibrating Beyond English](https://arxiv.org/abs/2601.18306v1), [CalibrationOutliers](../../../papers/CalibrationOutliers.md) | Fix sample count, total tokens, sequence length, attention backend and quantizer. Cross model generation with corpus and language. Separate pruning rows from PTQ. |
| Can selection protect uncertainty and accuracy at once? | [DPQ](https://arxiv.org/abs/2608.21019v1), [FragCal](../../../papers/FragCal.md), [Fragile inputs](https://arxiv.org/abs/2506.12044v2) | Fit mixtures on a disjoint split. Track multiple-choice confidence and answerability flips separately from average accuracy. Compare high doubt with a full-precision residual statistic. |
| Where does two-bit recovery come from? | [PV-Tuning](https://arxiv.org/abs/2405.14852v2), [Data-centric recovery](https://arxiv.org/abs/2610.28537v2), [QuIP#](../QuIP-sharp.md) | Start from identical quantized weights and retain an untuned reference. Cross calibration and recovery data. Report tunable parameters, tokens, elapsed time and stored bits. |
| Does a safe weight perturbation survive a change of domain? | [Q2N](https://arxiv.org/abs/2506.11044v3), [OSAQ](https://arxiv.org/abs/2605.04738v2), [DRQ](../DRQ.md) | Fit directions on one calibration corpus. Measure the same perturbation on held-out activation matrices, especially on rare examples and different languages. |
| Is the grid or the optimization order responsible? | [2PTC](https://arxiv.org/abs/2612.37417v1), [CDQuant](https://arxiv.org/abs/2406.17542v3), [QuantEase](https://arxiv.org/abs/2309.01885v2) | Compare one pass, two static passes and a refitted grid. Match grid size and outlier bytes, then separately match wall time. Log how often the layerwise acceptance rule changes the result. |
| Which inference work is actually removed? | [QUICK](https://arxiv.org/abs/2402.10076v1), [FLUTE](https://arxiv.org/abs/2407.10960v4), [T-MAC](https://arxiv.org/abs/2407.00088v2), [ResServe](https://arxiv.org/abs/2611.08713v1) | Compare only within hardware and precision families. Split offline packing, matrix multiplication, prefill, per-token latency and complete requests. Match CPU core count for T-MAC. |
| How should low-rank correction be priced? | [LQER](https://arxiv.org/abs/2402.02446v3), [QERA](https://arxiv.org/abs/2410.06040v2), [EoRA](https://arxiv.org/abs/2410.21271v6) | Start with the same quantized checkpoint. Match rank and factor precision, charge all bytes and kernel time, and exclude downstream fine-tuning runs from a PTQ-only comparison. |

## Using the files

- [Candidates](new_candidates.csv) records a primary URL, compared seed note, topic and rationale. Paths in `compare_with_seed_note` start at `ptq/`. Priority 1 marks 24 recommended follow-ups, 2 marks 26 direct comparators and 3 marks 4 specialized leads. These are editorial choices.
- [Reading ledger](reading_ledger.csv) records the screened version, coverage and remaining checks. Empty note paths mean no separate reading note from this screen.
- [Citation metadata](citation_metadata.csv) retains bylines, submission dates, version dates and pinned links. [BibTeX](candidates.bib) uses the first posting year and versioned eprint. Join these files on `paper_id` and cite with `short_key`.
- Run `python ptq/research_notes/discovery/wave2/validate.py` from the project root. This runs the [combined checks](../validate.py) and verifies this batch’s citation fields, priority and scope counts, local links and overlap with the original discovery list. It uses the standard library and local files.

| Scope | Rows | Inclusion principle |
|---|---:|---|
| Core | 28 | PTQ of existing LLMs, including transformation, fitting and error correction |
| Systems | 10 | Hardware or kernel work that changes practical execution of quantized models |
| Evaluation | 6 | Calibration or behavior under quantization |
| Hybrid | 6 | Recovery, training, optimized rounding or a mixed PTQ and fine-tuning comparison |
| Extension | 2 | Earlier BERT quantization and recurrent transformer calibration |
| Borderline | 2 | Outlier formation and a quality-targeted codebook study with limited evaluation |

## Search routes and overlap

Two targeted lookups covered calibration data and uncertainty. [PV-Tuning](https://arxiv.org/abs/2405.14852v2) came from line 59 of the discovery list (workspace file `tmp/discovery-list.md`). Twelve records had local review leads. The other 39 came from topical searches on arXiv for calibration, outliers, kernels, codebooks, evaluation, languages, vector quantization, low-rank corrections, FP4 and experts. I checked all 54 title strings, author lists, versions and version dates against their arXiv pages. This targeted sample cannot estimate field-wide coverage.

- First review batch (workspace file `ptq/rejected_papers/00-quick-review-summaries.md`) items 1, 3, 4 and 5 correspond to AXE, Q2N, PTQTP and binary output alignment.
- Second review batch (workspace file `ptq/rejected_papers/01-quick-review-summaries-batch2.md`) items 1, 2, 3, 5, 6, 7, 10 and 13 point to CDQuant, DiscQuant, QuantEase, CVXQ, LRQ, SINQ, OSAQ and pyramid vector quantization. The connection between [CVXQ](https://arxiv.org/abs/2409.02026v2) and its anonymous submission remains provisional. These links concern works and do not establish identical revisions.
- I set aside [Turning LLM Activations Quantization-Friendly](https://arxiv.org/abs/2506.01967v1) owing to substantial overlap in authors and scaling-before-rotation ideas with [SmoothRot](../../../papers/SmoothRot.md). They do have distinct arXiv IDs. [SignRound](https://arxiv.org/abs/2309.05516v5) is already indexed under its real ID despite a misleading source filename.
- [Outlier Suppression](https://arxiv.org/abs/2209.13325v3) predates [Outlier Suppression+](../../../papers/OutlierSuppressionPlus-Corrected.md). [QUICK](https://arxiv.org/abs/2402.10076v1) differs from [QUIK](https://arxiv.org/abs/2310.09259). [COMET](https://arxiv.org/abs/2410.12168v1) has “Partical” in its arXiv title. The citation files preserve that spelling.
