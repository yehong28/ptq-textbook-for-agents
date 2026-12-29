# What the PTQ reviews still tell us

**The strongest objections concern how to measure the claimed improvement.** The [PTQTP format in Appendix A.3](https://arxiv.org/html/2509.16989v1) takes 4.25 bits per weight at group size 128 under its stated packing. The [DLLMQuant timing table](DLLMQuant.md) gives 1.45× for LLaDA when dividing its displayed rates, alongside a printed 1.71×. Both discrepancies can be checked on a CPU.

Start with the [three proposed experiments](opportunities.md) or filter the [26-row review ledger](reconciled.csv) by method. Each record separates the saved objection, exact material checked, current assessment and remaining test. A negative venue decision describes one submission. Later publications sometimes change the evidence substantially.

## Coverage and limits

| Source | Records | What survives in the archive |
|---|---:|---|
| First summary (workspace file `ptq/rejected_papers/00-quick-review-summaries.md`) and seed catalog (workspace file `ptq/rejected_catalog.csv`) | 8 reviewed submissions | Seven sets of review summaries with ratings and confidence. The eighth has ratings and a summary of the meta-review and decision. |
| Second summary (workspace file `ptq/rejected_papers/01-quick-review-summaries-batch2.md`) | 17 reviewed submissions | Ratings, decisions and summaries based on roughly the first 450 characters of each weakness and 650 characters of each meta-review. Confidence values were not retained in this table. |
| [Microscaling workshop record](https://proceedings.mlr.press/v262/sharify24a.html) | 1 additional row | The seed catalog marks reviews unread. Only publication metadata and the abstract were checked. Exclude this row from decision counts. |

The 25 submissions comprise **23 recorded rejections and two withdrawals**. They include three QAT comparators and one evaluation study. The two archive summaries date to December 24, 2026. The 98 ratings are snapshots that may reflect later edits. The archive does not permit reliable recovery of the original ratings or comparisons across venue scales. Neither archive includes rebuttals.

The checks reached selected primary manuscript sections for **24 of those 25**. The remaining regurgitation study has only archived evidence here. If all examples were selected for exact full-precision recall, the design estimates retention and misses newly recalled items. The original protocol remains unverified. Direct access to live review threads encountered browser verification and API access errors. Review claims therefore come from the saved summaries. The linked submissions, preprints and published papers support checks of particular objections. A revision can contain evidence unavailable to the original reviewer.

Independent publication records were located for **11 of 25 reviewed works**, plus the workshop row. No acceptance rate follows from this selected set. Blank publication fields mean unresolved. In particular, the second archive’s suggested QuantEase journal placement remains unconfirmed.

## Corrections worth carrying forward

| Saved concern | What the checked material supports | What remains open |
|---|---|---|
| Output alignment collapses on Llama-2-13B PTB. | [v1, Table 2](https://arxiv.org/pdf/2512.21651v1#page=9) puts 3166 and the ARB-RC comparator 763.19 in the **first** Llama-2 column, headed 7/8B. Its 13B pair is 196.64 and 197.70. Table 5 favors the final FC placement. | Check the submission version and rerun the first column with consistent PTB tokenization. |
| CDQuant costs 5–10× GPTQ. | [v3, Table 7](https://arxiv.org/pdf/2406.17542v3#page=9) gives 1.65/0.30, 17.87/7.35 and 0.64/1.18 minutes for W4A16 FFN1, FFN2 and attention on Gemma-2-27B with eight H100s. The direction reverses on attention. | Recover the cited earlier Table 5 and compare full pipelines at matched quality. |
| SliM-LLM decodes more slowly than FP16. | [Submitted Table 5](https://openreview.net/pdf?id=tjlTczcnPz#page=9) supports this for Llama-2-7B on A800 at both two and three bits. [Published Table 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25aa/huang25aa.pdf#page=8) omits that model. Both versions have a faster three-bit Llama-1-7B row. | Preserve model, GPU, batch and code path when reporting a speedup. |
| QuantEase evaluates only perplexity. | [ICLR attachment, Figs. 1 and 3](https://openreview.net/attachment?id=I07KLz6Em1&name=pdf) also includes zero-shot LAMBADA. | Grouping and outlier-kernel overhead remain separate issues. |
| PrefixQuant lacks long-context and prefix comparisons. | [v2, Tables 11 and 13](https://arxiv.org/pdf/2410.05265v2) includes WikiText-2 at 8,192 tokens and compares QFeP and CushionCache at W8A8. | Verify retrieval at several depths and charge the extra prefix tokens. |
| SINQ lacks system results. | [Published Table 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/muller26a/muller26a.pdf#page=8) gives batch-one SGLang decode rates. W4A16 beats FP16 and roughly ties or trails AWQ. | Test longer prompts, larger batches and total serving time. |

**Filename warning.** The local [FPTQ manuscript](https://arxiv.org/pdf/2308.15987v1) and [SignRound manuscript](https://arxiv.org/pdf/2309.05516v5) have different arXiv identifiers. FPTQ’s highlighted comparison changes both method and precision. SignRound v5 §4.3 includes rounder and optimizer controls. Use the identifier for joins.

## Reuse the ledger

- `forum_id` uniquely identifies a submitted thread. `summary_file` is relative to the PTQ project, and `summary_item` identifies the section or row. For the first eight entries, the condensed wording in `saved_objection` comes from the seed catalog. For batch two, it comes from the corresponding issue cell.
- `paper_id` uses the arXiv identifier or a forum fallback. The [seed catalog](../../paper_catalog.csv), [first discovery list](../discovery/new_candidates.csv) and [second list](../discovery/wave2/new_candidates.csv) match 7, 3 and 12 rows respectively via `catalog_join`, `discovery_join` and `discovery_wave2_join`. LoRC → ZeroQuant-V2 and the anonymous CVXQ match are provisional. Filter `identity_note` before deduplication. Paper matches identify work families. Manuscript versions can differ.
- `manuscript_url` and `materials_checked` identify the evidentiary basis. `publication_url` records a separate publication check. `assessment`, `finding` and `open_check` are judgments made here. Use `decision_from_archive` for the archived venue outcome.
- Run `python -B ptq/research_notes/reviews/checks.py` from the workspace root. The [standard-library checks](checks.py) compare IDs, decisions, scores and joins with the local archives, recalculate [34 DLLMQuant averages](DLLMQuant_averages.csv), serialize a synthetic two-plane fixture and verify the [analytical examples](opportunities.md). They require no network or checkpoints. They do not independently retrieve the external tables.
