# Calibration and held-out question overlap

[Experiment 2](../README.md#2-distinguish-format-content-and-answer-exposure) asks whether apparent transfer survives removing shared items. [FragCal Table 59](https://arxiv.org/pdf/2611.11079v1#page=44) reports normalized question-key and completion matches and leaves full-item verification open. This offline check produces **pairs for manual review**. It does not estimate an accuracy effect, establish leakage or recreate the paper’s unpublished intermediate files.

## Try the synthetic example

Run from the workspace root with Python 3.10+ and the standard library.

```powershell
Set-Location ptq/research_opportunities/overlap
python -B audit.py example_calibration.jsonl example_heldout.jsonl
python -B audit.py example_calibration.jsonl example_heldout.jsonl --threshold 0.9 --output strict.json
python -B test_audit.py
```

The default example compares [six calibration rows](example_calibration.jsonl) against [four held-out rows](example_heldout.jsonl). It flags **five pairs touching three held-out rows**. The stricter threshold removes the 6/7 near match, leaving four pairs. Output is JSON with settings, denominators, counts and matched IDs. The report omits question text and answers. Use opaque IDs. The optional output file must be new.

## Prepare the inputs

Use UTF-8 JSON Lines with one logical item per line **before document packing**. Each side needs unique string IDs. Retain a separate map from item IDs to source, seed, arm and packed document.

| Field | Calibration pool | Held-out pool |
|---|---|---|
| `id` | Required opaque string | Required opaque string |
| `stem` | Question or context actually shown | Comparable question or context |
| `options` | List of displayed option texts, without A/B labels | List of option texts in any order |
| `completion` | A continuation or answer actually displayed | Held-out correct continuation to search for |
| `text` | Extra exposed prose, including prose-only controls | Omit |

Omit absent fields. Options require a stem. A row needs a stem, completion or calibration text. Do not include an unshown gold answer on the calibration side. Keep the same context convention across pools. For item checks, split packed material using known source offsets. The tool cannot recover question boundaries from arbitrary prose.

## Interpret the flags

| Flag | Rule | Caution |
|---|---|---|
| `stem_exact` | Equal ordered normalized stem tokens | Generic stems recur in unrelated questions. |
| `stem_options_exact` | Same stem plus equal nonempty option multisets, preserving repeated choices | Also counts as `stem_exact`. Answer designation can differ. |
| `heldout_completion_span` | A held-out completion of at least four normalized tokens occurs contiguously in one calibration field, including a single option | Merely displaying an option does not reveal whether it was marked correct. Shorter completions are counted as skipped. |
| `near_stem_candidate` | Different normalized stems, each with at least five distinct tokens, whose token-set Jaccard similarity is at least 0.8 | Word order and repetition are ignored. A changed name, number or negation can reverse meaning. |

Counts by flag overlap. One calibration and held-out ID pair appears at most once. Normalization applies Unicode NFKC and case folding, maps the Unicode minus sign to ASCII, and extracts alphanumeric runs and selected arithmetic symbols. It drops most punctuation. Check mathematical expressions, accents, language-specific word boundaries and short generic text by hand. Near matching covers structured stems only. Completion matching checks individual fields and never joins adjacent options. Paraphrases and partial overlaps can escape detection.

## Workload and verification

[The program](audit.py) indexes the held-out set and streams calibration records. For a calibration stem with n distinct tokens, Jaccard ≥ t requires at least ceil(t × n) shared tokens. Querying the n − ceil(t × n) + 1 least frequent tokens therefore finds every eligible candidate, then a full set comparison filters them. Completion search anchors each ending on a rare token and verifies the full span.

The default limits are two million candidate visits and 50,000 flagged pairs. Exceeding either stops the run before report creation. Split the calibration file into disjoint shards if necessary. Merge matched ID pairs and recompute unique held-out counts across shards. Use `--max-checks` to change the visit budget and `--min-completion-tokens` to change the completion cutoff. These limits do not bound the RAM needed for the held-out index.

[Six tests](test_audit.py) exercise normalization, duplicate options, span boundaries, invalid input, workload limits and file protection. A seeded comparison checks indexed near matches against all 2,500 synthetic pairs at each of three thresholds. No benchmark data was downloaded or tested.

Before fitting, review candidates against both original records, classify them with a fixed rubric, and freeze the exclusion list. Apply the same source-item exclusions across all five arms, resample within source and length strata, and verify actual token totals. Report results before and after exclusion alongside the numbers reviewed, confirmed, ambiguous and replaced.
