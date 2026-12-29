# PTQ discovery, first 50 additions

The 96 starting works have **50 additional primary records** as of 26 December 2026 UTC. Twelve have focused readings below. The other 38 have title and abstract screening only. This is a targeted search, biased toward work that supports a specific comparison with a seed paper. No experiment was rerun.

## Where the evidence changes a decision

| Question | What to check first |
|---|---|
| Does calibration length help? | [MaCa](MaCa.md) improves the mean in 35 of 36 paired settings. [Calibration execution](calibration-execution.md) shows a length advantage changing with the attention backend in a different setup. Fix execution before interpreting length. |
| Is lower reconstruction loss enough? | [HIGGS](HIGGS.md) tests a small-error model. [DRQ](DRQ.md) checks sensitivity to activation shift. [CoreQ](CoreQ.md) changes how much previous-layer error enters the calibration target. They measure different errors. |
| What does recovery cost? | [QuIP#](QuIP-sharp.md) separates tuned and untuned runs. [TesseraQ](TesseraQ.md) gives a small-budget configuration and a reproducible discrepancy in hardening order. |
| Can a low-bit speed claim survive a closer look? | [Reasoning cost](reasoning-cost.md) compares length and accuracy across 96 task cells. [DLLMQuant](DLLMQuant.md) has an arithmetic inconsistency in the throughput table. |
| How many bits are actually stored? | [TurboQuant](TurboQuant.md) has a channel-budget discrepancy. [AnTKV](AnTKV.md) requires separate accounting for anchors and centroids. |
| Can recovery exceed 100%? | [Schur Replay](Schur-Replay.md) shows how a gain on the largest dataset can outweigh a net loss on the other six. |

## Files and definitions

- [Candidates](new_candidates.csv) gives the primary link, topic, proposed comparison and reason. Each `compare_with_seed_note` path starts at `ptq/`. Priority 1 identifies the strongest comparisons for follow-up, 2 a direct comparator and 3 a specialized extension. Priority expresses editorial judgment.
- [Reading ledger](reading_ledger.csv) gives the inspected version, coverage, gaps and note path relative to this directory. “Primary text” means that specified parts were read. It makes no claim of complete visual or appendix coverage.
- [Citation metadata](citation_metadata.csv) and [BibTeX](candidates.bib) use the screened arXiv version. Join CSV files on `paper_id` and use `short_key` for citations. Year refers to first posting. Check the version date when linking to a particular claim. Conference publication status was outside this screen.
- [MaCa data](maca_table1.csv) and [reasoning data](reasoning_cost.csv) retain source locators. Differences are quantized variant minus reference in percentage points. Blank group size means unspecified in the source table. The break-even ratio uses reasoning tokens only.
- [Validation](validate.py) checks identifiers, normalized titles, source dates, joins, reference keys, seed paths and numerical derivations. Run `python ptq/research_notes/discovery/validate.py` from the workspace root. Validation is local and does not check live URLs.

| Scope | Count | Meaning at screening |
|---|---:|---|
| core | 29 | Method, calibration or scaling study directly relevant to compressing an existing LLM or KV cache |
| evaluation | 7 | Benchmark or behavior study of quantized models |
| hybrid | 7 | Relevant PTQ experiment alongside tuning, training, pruning or additional recovery |
| borderline | 4 | Relevant mechanism, with training or update scope unresolved |
| extension | 2 | Vision-language experiment that may transfer to text LLMs |
| systems | 1 | Execution of already quantized weights |

## Search and identity checks

I used the local discovery list (workspace file `tmp/discovery-list.md`) as leads and checked the corresponding arXiv pages. Follow-up searches targeted named methods, calibration and generalization, reasoning, mixed precision in experts, microscaling, low-bit kernels and KV compression. The candidates file records the source route for each row. Neither venue counts nor coverage of this list estimate total literature coverage.

The baseline is the 94 [indexed source IDs](../../inbox/source-index.csv) and the two manual QuIP and GPTQ geometry notes. A review mention or a citation in a chapter does not establish a paper reading.

| Lead | Treatment |
|---|---|
| LLMC, discovery list line 69 | The linked [2410.03750](https://arxiv.org/abs/2410.03750) is SQFT. Use [2405.06001](https://arxiv.org/abs/2405.06001) for LLMC. |
| DLLMQuant, lines 92 and 95 | One preprint. The review summary (workspace file `ptq/rejected_papers/00-quick-review-summaries.md`) precedes this reading. The [ICML version](https://proceedings.mlr.press/v306/xu26h.html) has a changed title and byline. |
| TesseraQ | Existing review overview (workspace file `ptq/rejected_papers/01-quick-review-summaries-batch2.md`), new primary-text and code check. |
| VLMQ, line 78 | [2508.03351v3](https://arxiv.org/abs/2508.03351v3) now uses the title SalQ-VLM. |
| GPTQv2 and GPTAQ | [2504.02692](https://arxiv.org/abs/2504.02692) was already indexed. |
| QuIP and QuIP# | Separate works with distinct arXiv IDs. |
| [LittleBit](https://arxiv.org/abs/2506.13771) and [SQFT](https://arxiv.org/abs/2410.03750) | Set aside here because their abstracts emphasize QAT or downstream adaptation. |

