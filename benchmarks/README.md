# Paper-reported quantization results

**Partial extraction, in progress.** [Combined JSONL, gzip](combined.jsonl.gz) · [Example paper shard](shards/2210.17323.jsonl) · [Coverage and gaps](coverage.jsonl) · [Paper versions](papers.jsonl) · [Schema](schema.json)

Each line represents one reported result cell, including comparisons and unavailable cells. Use `status` before reading `score`. No benchmarks were run. A manuscript can repeat a value, quote another method, give different numbers on different pages, or report a mean without specifying its components. Each occurrence stays attached to the reporting source. Do not take an unweighted average across these rows or rank methods across incompatible configurations.

## Load and check

Run these commands from this directory with Python 3.10 or later. Reading the files requires only the standard library.

```shell
python -B -X utf8 load.py --limit 0
python -B -X utf8 load.py --core --limit 0
python -B -X utf8 load.py --key 2210.17323 --where model=OPT-175B --where method=GPTQ
python -B -X utf8 load.py --where benchmark=WikiText2 --where weight_bits=3
python -B -X utf8 build.py
python -B -X utf8 test_dataset.py
```

```python
from load import load, decimal_score
for cell in load("2210.17323", locator="Table 3", model="OPT-175B", method="GPTQ"):
    print(cell["weight_bits"], decimal_score(cell), cell["source_url"], cell["page"])
```

`load()` streams the combined file. A key selects a shard. Filters are exact matches, including case and punctuation. Use strings for bit counts. `decimal_score` returns a Decimal for a plain finite numeric token and None otherwise. The raw JSONL never uses JSON floats for reported scores.

Use `--core` or `from load import load_core` to select all reported comparisons in the 69 core methods papers. This includes baselines. The [core index](core.jsonl) links each reporting paper to the textbook walkthrough, chapter IDs, evidence type and result shard. Its `walkthrough` path starts at the repository root. Its `shard` path starts in this directory. The join uses `paper_id` because a walkthrough can use an arXiv identifier while the results cite the proceedings edition. A source trace does not validate the reported score.

## Coverage

[Progress report](progress.json) counts catalog entries by extraction state and source type, including a separate count for the textbook’s [core methods](../ptq/repository-walkthroughs/core/README.md). It also gives cell counts, distinct combinations of paper, page and locator, missing source keys, and the byte length and SHA-256 of the **decompressed** combined file. One table can yield multiple panels or span multiple pages. A paper with one transcribed table can still have many results outstanding.

`cells_with_non_null_metadata` counts populated fields over all cells, including unavailable measurements. A null can mean the reporting source omitted the detail, that the field does not apply, or that extraction has yet to establish it. Some model names already identify a checkpoint, while others identify only a family. A non-null field alone cannot establish comparability.

* [papers.jsonl](papers.jsonl) carries one record per catalog ID, including title, venue, year, source URL, version, source type, identity check, available document and text hashes, and archive information. A catalog ID and a manuscript version are different identifiers. The same work can appear in more than one venue. Archive revisions identify the source collection. They do not establish an OpenReview note revision. A live URL may serve a different revision.
* [coverage.jsonl](coverage.jsonl) has a source key, extraction state, counts by status, inspected locations, scope note and optional shard path. **Partial** means at least one result panel has been transcribed. It never certifies complete main-text, appendix, review or discussion coverage. **Inspected** means the inspection notes under `reviewed/` document a source check without a transcribed result. **Screened** means only automated source and caption checks in this dataset. **Missing** means no verified primary text was available. **Reference** identifies a collection link. An empty result set makes no claim about the paper’s contents.
* [screening.jsonl](screening.jsonl) lists possible captions as `[page, kind, label]` and a heuristic references or appendix boundary. Extraction can split headers, reorder columns, miss captions, or mistake references in prose for captions. Figures or tables after the boundary can still belong to the main text. Candidates are never promoted to scores by this screening step.
* One [preprint fallback](sources/3CGpIeU212.py) uses the figure labels in arXiv 2306.08744v1. The source matches the work by title and abstract. The OpenReview submission revision remains unverified. Filter on `source_status` in the paper catalog to exclude this source.
* The intended scope includes open-weight checkpoints, their comparators, and efficiency measurements. Some papers name only an architecture, use their own trained models, or give no release information. Inclusion does not verify weight availability or licensing. Treat model labels and reported aggregate names literally. Do not infer checkpoint identities, model access, benchmark versions or defaults from a method name.
* The three catalog PDF requests for `UmfdN8rahl`, `tz9iIJtGgu` and `zX0LqTw80H` returned HTTP 403. Their archived texts were missing or failed prior identity checks. No other paper supplies their scores.

## Observation fields

The [JSON Schema](schema.json) lists all required keys. Unspecified values are null. Do not substitute zeros or treat two unspecified protocols as evidence of a match.

| Fields | Meaning |
|---|---|
| `id`, `paper_id`, `version` | Snapshot-local observation key, original reader ID and identified edition. Join `paper_id` to the paper catalog here. A null version means the exact revision was unavailable. |
| `source_url`, `pdf_sha256`, `text_sha256` | Primary document and available content hashes. For archived submissions check the archive metadata in `papers.jsonl`. |
| `page`, `locator`, `panel`, `row`, `column` | One-based PDF page, named table, figure or passage, then one-based extraction coordinates within the paper. Panel coordinates follow the transcription, which may transpose a table or split it into blocks. A web article has no PDF page. |
| `method`, `model`, `checkpoint` | Reporting paper's method or baseline, model variant and explicit checkpoint if separately given. Check notes for numbers quoted from earlier work. |
| `weight_bits`, `activation_bits`, `kv_bits`, `format`, `group_size` | Reported precision and grouping. A nominal bit width does not determine storage cost. Cache or layer differences can appear in notes. |
| `calibration`, `training`, `mixed_precision`, `effective_bits` | Calibration inputs, fitting recipe, exceptions or allocations, and the reported storage rate. Preserve qualifiers, including side-information markers. |
| `benchmark`, `benchmark_version`, `split`, `shots`, `prompt`, `evaluator`, `protocol` | Dataset or workload and evaluation conditions. Retain distinct task subsets, context lengths, seeds and prompt schemes. |
| `metric`, `direction`, `unit`, `hardware`, `notes` | Quantity, optimization direction where meaningful, scale, device context, and other caveats. Distinguish memory, latency, relative speedup and throughput. Scores are never silently rescaled. |
| `reported`, `score`, `status` | Original cell token and usable score string. Numeric tokens preserve trailing zeros and scientific notation. Expressions preserve inequalities, uncertainty and other notation as strings. Missing cells, OOM and failed or nonfinite runs retain the source token with a null score. |

Always read the reporting paper's notation. For example, the [RCP transcription](sources/2502.15779.py) records `Inf` as an expression because the paper uses it for values exceeding 100. Elsewhere a nonfinite result has a null score. On WizardCoder-7B, [BitDistiller](sources/2402.10631.py) reports 36.59 on HumanEval in Table 2 and 36.58 in Table 4. Both survive filtering by method and model.

## Provenance and maintenance

The [source transcriptions](sources/2210.17323.py) under `sources/` describe shared settings, column dimensions, row dimensions and printed tokens. Row-specific settings override column settings, which override shared settings. Figures use printed values only. Read the original source before comparing results. Automated checks cannot prove that a score is under the correct grouped header or that two papers use identical protocols.

After editing a transcription, run `python -B build.py --write` and the checks above. The builder expands each panel, validates its shape and source page bounds, and compares every row through both loading paths. `build.py --check-source` additionally requires the research workspace. It checks the archived text hash and the presence of numeric components on each cited page. A match cannot verify signs, column alignment, protocol or interpretation. Independent replication would require separate experiments.

[Visual checks](visual-checks.json) identify image-only panels transcribed by reading the rendered PDF. Each record specifies a one-based page and the left, top, right and bottom crop coordinates in PDF points measured from the top left. The builder checks the recorded PDF hash against the inventory and the transcription hash against the script with LF line endings. The visual panels bypass the page-text token check. Recheck these regions visually before updating their transcription hashes.

`scan.py` is for maintainers with the original external source caches and PyMuPDF. It regenerates source and caption inventories from the offline reader, proceedings manifests, ICLR text archive and catalog PDFs. Those downloads, private workspace paths and third-party repositories are excluded from this dataset. Keep new extractions separate from the method chapters and label any remaining gaps in the per-paper coverage note.
