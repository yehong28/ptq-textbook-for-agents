# ICLR quantization submission inventory

Excel workbook (workspace file `quantization.xlsx`) · Submission CSV (workspace file `ptq/research_notes/iclr_inventory/submissions.csv`) · [Counts by year](counts.csv) · Source snapshots and checksums (workspace file `ptq/research_notes/iclr_inventory/sources.json`) · [200-paper reading index](../../literature_index.csv)

This screen found **2,016 distinct submission forums** across 81,652 main-track ICLR records in Paper Copilot’s 2024–2027 snapshots. A forum is a conference submission. A work can appear in multiple forums after resubmission or a title change. The 200-paper reading index uses arXiv work IDs and records reading depth separately.

| ICLR cycle | Main-track forums | Word in title | Word in title or keywords | Word in abstract | Word in any of four fields | Including named methods and formats | LLM and PTQ signals |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2024 | 7,404 | 53 | 71 | 111 | 120 | 120 | 16 |
| 2025 | 11,672 | 119 | 165 | 285 | 294 | 295 | 35 |
| 2026 | 19,814 | 226 | 284 | 474 | 486 | 494 | 77 |
| 2027 | 42,762 | 470 | 712 | 986 | 1,063 | 1,107 | 223 |

## Using the spreadsheet

For a broad 2027 reading queue, filter to 2027 and a nonempty `word_fields`. For a large-checkpoint PTQ queue, use `priority` and start with **LLM + PTQ + size mention**. In 2027 this returns 16 forums. Across all four years it returns 32. These metadata mentions can describe a baseline or a model family. The primary-text [scale readings](../scale_discovery/scale_candidates.csv) identify the checkpoint actually evaluated, the quantization target and the table or section supporting the claim.

The 30 large-model readings have distinct arXiv IDs outside the initial 200. In 26 of those readings the largest verified checkpoint is in the 50B–500B range. Four extend to 671B. The [ICLR proceedings sheet](../iclr_proceedings/proceedings.csv) supplies individual presentation pages for 88 entries in 2025 and 2026. Of these, 87 match screened forums. The additional entry concerns [low-precision FlashAttention training](https://iclr.cc/virtual/2026/poster/10011903).

Three 2027 submission abstracts illustrate why the measurement scope matters for very large checkpoints. The examples below are author-reported. The inventory preserves the original forum IDs.

| Submission | Checkpoint | What the abstract reports |
|---|---|---|
| [ThinQuant](https://openreview.net/forum?id=EQuFNpm6gc) | Llama 3.1 405B | Just over two hours on one H200 for **rotation calibration**. A budget for the full export also needs loading, quantization and packing times. |
| [Schur Replay](https://openreview.net/forum?id=ek3P1MI4Sa) | Qwen3.5-397B-A17B | Reports **per-layer calibration** speedups against two implementations. The system keeps one layer on the accelerator and distributes rows across devices. |
| [CAJQuant](https://openreview.net/forum?id=2hbehF9EBG) | Llama 2 70B | Reports about five hours for **2-bit quantization**, group size 128, on one A100 80GB. |

## Search and identity

Each query runs separately on title, keywords, abstract and TLDR. The word screen recognizes English forms such as *quantization*, *quantisation*, *quantized* and *quantizer*. The methods and formats screen adds names such as GPTQ, AWQ, PTQ, W4A16 and NVFP4. The latter finds 44 additional 2027 records. The field-specific counts overlap. Restricting the 2027 search to the noun *quantization* or *quantisation*, including plurals, across any field gives 921 forums. The screen includes vector quantization, tokenizers, QAT and other uses of these terms.

The priority rule tests for language-model names or terminology and PTQ terminology or selected method names anywhere in the same record. Explicit PTQ language and method names may refer to baselines. A separate flag records QAT terminology. Size matching recognizes locally identified parameter counts or model-name suffixes in the 50B–500B range. For BF16 weights alone this corresponds to roughly 100 GB–1 TB in decimal units. The rule can miss models described only in the full text and models identified by an alias. Parameter count and peak calibration memory measure different quantities.

Each row carries its source status and forum URL. Records from workshops are excluded. Exact duplicate forum IDs within a conference are counted once. The 2027 snapshot labels 906 candidates Active, 149 Withdraw and 52 Desk Reject. Active describes the snapshot and leaves the final decision unresolved. The workbook cross-references the 200-paper library through established review-forum links and unambiguous normalized title matches. A blank join leaves identity unresolved. [Public paper table](https://papercopilot.com/paper-list/iclr-paper-list/iclr-2027-paper-list/) · [Pinned source revision](https://github.com/papercopilot/paperlists/tree/c9e8ea38d659b1bac5afd31e1c21d8054ec6d4f9/iclr)

## Rebuild

Excel replaces one XML-incompatible control character in the keywords for forum `sJ7KUx26PC` with a space. The submission CSV preserves the original field.

From the workspace root, run the following commands in order. The first retrieves the pinned public data. Screening then runs offline. The Excel exporter uses the bundled Codex Node runtime and `@oai/artifact-tool`. Set `PTQ_NODE_HOME` to that runtime if using a different installation. Reading the finished workbook only requires an XLSX viewer.

```text
python -B ptq/tools/fetch_iclr_metadata.py --revision c9e8ea38d659b1bac5afd31e1c21d8054ec6d4f9
python -B ptq/tools/build_iclr_inventory.py
python -B ptq/tools/export_iclr_workbook.py
```
