# ICLR quantization papers, 2025 and 2026

[Open the 88 paper records](proceedings.csv) · [Search the broader submission inventory](../iclr_inventory/README.md) · [Check the main reading index](../../literature_index.csv)

I checked individual presentation pages and abstracts in the [ICLR 2025 program](https://iclr.cc/virtual/2025/papers.html) and [ICLR 2026 program](https://iclr.cc/virtual/2026/papers.html). **78 of the 88 papers have no identified match in the 200-paper index.** Of those 78, 19 are in the LLM quantization category. The other categories cover deployment, analysis, training and adjacent model families. Each CSV row records what the authors investigated and links to the conference abstract.

| ICLR year | Presentation pages | Forum IDs | arXiv matches | In reading index | Additional screens |
|---|---:|---:|---:|---:|---:|
| 2025 | 31 | 31 | 29 | 4 | 27 |
| 2026 | 57 | 57 | 50 | 6 | 51 |
| Total | 88 | 88 | 79 | 10 | 78 |

## Reading routes

| Question | Start with | What to check in the full papers |
|---|---|---|
| Can a checkpoint much larger than device memory be quantized on two GPUs? | [LeanQuant](https://iclr.cc/virtual/2025/poster/30168) and [SeedLM](https://iclr.cc/virtual/2025/poster/28000) | LeanQuant reports a 21-hour run on Llama 3.1 405B with two 48 GB GPUs. Check host memory, checkpoint passes and which operations the clock includes. SeedLM gives a calibration-free comparison with a different weight representation. |
| Which output should calibration reproduce? | [CBQ](https://iclr.cc/virtual/2025/poster/28924), [Rethinking Residual Errors](https://iclr.cc/virtual/2026/poster/10010030) and [Qronos](https://iclr.cc/virtual/2026/poster/10011286) | Identify whether the target uses original or compensated weights, which inputs carry prior quantization error and how long teacher activations stay resident. |
| What makes a low-rank correction inexpensive at inference? | [GlowQ](https://iclr.cc/virtual/2026/poster/10007786) and [SERQ](https://iclr.cc/virtual/2026/poster/10007493) | Count shared projections, stored factors, extra intermediate activations and launches at a fixed batch size and effective bit rate. |
| Could the training schedule explain a PTQ result? | [Scaling Laws for Precision](https://iclr.cc/virtual/2025/poster/27832) and [Training Dynamics Impact Post-Training Quantization Robustness](https://iclr.cc/virtual/2026/poster/10008797) | Compare checkpoints at matched learning-rate phase as well as matched token count. The second paper reports that validation loss and quantization error can diverge after learning-rate decay. |
| Should each smaller quantization block improve accuracy? | [Is Finer Better?](https://iclr.cc/virtual/2026/poster/10011619) and [Microscaling FP4](https://iclr.cc/virtual/2026/poster/10006478) | Separate quantization of the scale itself from value rounding, then account for the extra scale bytes per weight. |

Two of the additions, LeanQuant and STBLLM, already have more detailed evidence in the [large-checkpoint reading table](../scale_discovery/scale_candidates.csv). Join on the arXiv identifier to avoid counting them twice.

## How to interpret the CSV

- **Evidence.** Each `canonical_source` is the ICLR presentation page used for the title, author list and abstract note. I looked for quantization terms, low-bit formats, named techniques and related applications, then followed selected links in the official program. The selection is purposive. It cannot estimate acceptance rates or exhaustive conference coverage. The notes summarize abstracts. I did not use them to establish exact experimental controls, independently verified speedups or decision histories.
- **OpenReview.** I matched program titles by year to the versioned Paper Copilot metadata in the inventory source manifest (workspace file `ptq/research_notes/iclr_inventory/sources.json`) and checked the forum identifier against each record's BibTeX URL. All 31 links for 2025 also match the snapshot's ICLR page URL. For 2026 the snapshot often points to OpenReview itself. The conference page is the primary evidence of program inclusion. I did not read review threads for this sheet.
- **One title changed.** In 87 cases the presentation title and snapshot title agree exactly. For [Not All Bits Are Equal](https://iclr.cc/virtual/2026/poster/10008643), the [program index](https://iclr.cc/virtual/2026/papers.html), [forum](https://openreview.net/forum?id=b6qQmQ2F13) metadata and [arXiv record](https://arxiv.org/abs/2510.10964) use the earlier subtitle. The index leads to the renamed page with the same five authors. The CSV retains both titles.
- **arXiv.** 71 identifiers matched the normalized presentation title and corresponding authors. Eight additional matches used author and method evidence across title changes. These are COAT, From Attention to Activation, Spectra, SVDQuant, Metis, QuRL, Not All Bits Are Equal and Q&C. Compare `arxiv_title` with `title` to inspect them. Nine unresolved matches have empty fields. Store `arxiv_id` as text in spreadsheets so trailing zeros survive.
- **Local joins.** I checked normalized primary and alternate titles, forum IDs and confirmed arXiv IDs against the reading index. Blank `literature_index_id` means no match was established. The submission screen (workspace file `ptq/research_notes/iclr_inventory/submissions.csv`) contains 87 of the 88 forum IDs. Its only gap in this cohort is [low-precision FlashAttention training](https://iclr.cc/virtual/2026/poster/10011903). Use `forum_id` to join submission records. Use the paper-level identifier to deduplicate versions of a work.
