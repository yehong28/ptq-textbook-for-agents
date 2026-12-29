# Query-Agnostic Visual KV Compression at Matched Memory Budgets

Coverage | Paper: pp. 1–33 of 33 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=H32vOZB00e#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=H32vOZB00e) · [Chair](https://openreview.net/forum?id=H32vOZB00e&noteId=15LxZC4k7L) · [Reject](https://openreview.net/forum?id=H32vOZB00e&noteId=23PnZqzOfI)

## How much is one more visual token worth?

The service builds a visual prefix before seeing any question. To simulate that constraint, the authors split prefill so the question and first answer token already use the compressed state. Appendix B.1 (p. 16) records rerunning summaries after discovering their original readout operated only at decode. The central experiment fixes a bf16 core of about one fifth of visual tokens, then spends extra memory on either 17 evenly spaced discarded tokens or tiled statistics (pp. 3–4, 8). This separates the selector from the information retained about what it discarded.

At 150 examples per model and task, sampling leads or ties the 16-tile summary in eight point estimates. Only Qwen2.5-VL ChartQA has a paired interval above zero, +0.087 [0.033, 0.147] (Table 3, p. 8). With a quantized core and deeper eviction the design also changes to 48 examples and a different summary. One of four primary comparisons passes the rule (Tables 27–28, pp. 29–31). This leaves the robustness question open.

## Three tests of the interpretation

[xEc1](https://openreview.net/forum?id=H32vOZB00e&noteId=8KBacITypa) constructs a case with identical keys. Replacing n entries with one divides their unnormalized attention mass by n, even without any positional cancellation. Counts, then position-aware merging, would isolate two changes confounded in the baseline. Also, sampled tokens can supply the numerator and mass in Eq. 2. Proposition 1 bounds single-query reconstruction headroom, while Proposition 2 concerns permutation-invariant value moments alone (pp. 4–5, 14). Neither excludes a useful joint key–value estimator.

The same reviewer catches a consequential ambiguity in Tables 20–24. The review reads the middle columns of Table 21 as reversing the claimed K effect. Flattened columns prevent resolving that visually here. An independent check favors the accounting objection. For 576 positions and 128 dimensions, K grouped every 32 tokens and V by row require 2,304 + 576 groups. Four metadata bytes each divided by 73,728 INT4 payload bytes gives 15.625%, consistent with 3.46× effective compression, close to p. 28’s 3.44×. The 6.2% and 3.76× on p. 27 fit both tensors grouped by row.

[eBfi](https://openreview.net/forum?id=H32vOZB00e&noteId=cNemEOkVKK) wants vision-side and KVzip selectors, reference quantizer checks, and equivalence tests. Qwen TextVQA falls from 0.536 to zero under asymmetric row scaling despite smaller error (p. 21). That merits verification before interpreting error direction. The dispersion probe uses one sample and head (pp. 18–19). The headline latency gain includes reuse. Relative to an already cached prefix, Table 2 gives about 1.38× and 1.24× across a microbenchmark with six images and reused questions, without scoring answers (pp. 7, 19). [8ph5](https://openreview.net/forum?id=H32vOZB00e&noteId=cJGspTRJKG) independently flags the dependence on grouping, weak summaries and low power, seeking larger samples and another model or prefix type.

## Match the resource that buys the improvement

The [chair](https://openreview.net/forum?id=H32vOZB00e&noteId=15LxZC4k7L) records no rebuttal before [rejection](https://openreview.net/forum?id=H32vOZB00e&noteId=23PnZqzOfI). Sampling gets 8,704 bytes per layer and KV head versus 8,196–8,256 for summaries (pp. 17–18). The whole-cache difference fits the main tolerance, yet the incremental budget favors sampling. Repeat with 16 tokens, then 17. Report both sides of the indivisible-token boundary, alongside a prespecified equivalence margin and construction time per image.

Authors disclose assistance with code, numerical analysis and drafting (p. 10). The extraction ends in Appendix H (p. 33). Cross-referenced J and L are absent, also flagged by eBfi in the submission.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [xEc1](https://openreview.net/forum?id=H32vOZB00e&noteId=8KBacITypa) | 70 | substantive | Reconstructs metadata from group counts and supplies an identical-key control. The column mapping remains unresolved without a reply. |
| [eBfi](https://openreview.net/forum?id=H32vOZB00e&noteId=cNemEOkVKK) | 70 | substantive | Separates incremental latency from prefix reuse and identifies the one-head diagnostic and an equivalence test. Reference implementations were requested but untested. |
| [8ph5](https://openreview.net/forum?id=H32vOZB00e&noteId=cJGspTRJKG) | 50 | mixed | Recognizes grouping sensitivity and the limited bf16 scope. Requests expansion without isolating a specific alternative explanation. |

<!-- checked pages=1-33 reviews=all discussion=all -->
