# ByteKV: Reusable KV Cache Compression via Bit Allocation and Model Adaptation
Coverage | Paper: archived extracted text pp. 1–36 of 36 including appendices. Figure images and separate revisions excluded | Reviews: 5/5 | Discussion: all archived notes including 13 author responses, 5 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=seKHg9ZiYL) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=seKHg9ZiYL&noteId=dDrRAOI4iF)

## What gets stored and who can read it

[Sections 3–4, pp. 3–5](https://openreview.net/pdf?id=seKHg9ZiYL#page=3) start with a prefix that must serve unknown later questions. At 3% of dense 16-bit KV payload, four-bit coding preserves roughly 12% of context positions. The first four and last 32 consume part of that allowance. The model keeps full-precision weights and an uncompressed question and generation tail. A rank-64 LoRA shared across prefill and decode adjusts Q/K/V/O through the fixed sparse quantizer using next-token KL to a full-cache teacher. Discrete indices are outside the gradient. Changing hidden states still changes later KeyDiff selections. Even V-only adaptation moves the later key rankings [pp. 23–24](https://openreview.net/pdf?id=seKHg9ZiYL#page=23).

[Table 1, p. 6](https://openreview.net/pdf?id=seKHg9ZiYL#page=6) decomposes the nominal 3% Llama result on RULER. Frozen KeyDiff at 16 bits scores 26.47. Trading precision for coverage gives 62.45 and adding adaptation 68.06 against a full cache at 95.75. Charging scales, offsets, indices and rounding brings the allowance down to 2.70% nominal for Llama. Within the standalone evaluator frozen and adapted four-bit scores become 61.29 and 66.81 [Appendix A.2](https://openreview.net/pdf?id=seKHg9ZiYL#page=17). Two of four seeds actually hurt at the mild 10% budget despite a positive example bootstrap conditional on those four fits [p. 18](https://openreview.net/pdf?id=seKHg9ZiYL#page=18).

## A reviewer discovers a hidden intervention

[DFvD](https://openreview.net/forum?id=seKHg9ZiYL&noteId=frjJ9MOSln) treated the coverage gain as prior art, questioned the value of combining established techniques and asked why original KVzip at 90.50 on Llama at 10% was effectively buried in [Table 9](https://openreview.net/pdf?id=seKHg9ZiYL#page=22). The [initial reply](https://openreview.net/forum?id=seKHg9ZiYL&noteId=D6SstUK44b) separates training stages, cites the fixed-position gain, clarifies Figure 2's arrows and concedes the native baseline wins there. [Further explanation](https://openreview.net/forum?id=seKHg9ZiYL&noteId=TeBXPHFhs9) and a [specific request for the row](https://openreview.net/forum?id=seKHg9ZiYL&noteId=xHmCWZJdfq) led to a [rerun protocol](https://openreview.net/forum?id=seKHg9ZiYL&noteId=KXr2RPnlKf), [six matched results](https://openreview.net/forum?id=seKHg9ZiYL&noteId=jPX9dDcb5z) and [revision announcement](https://openreview.net/forum?id=seKHg9ZiYL&noteId=IVA5R9Hvr0). The matched 16-bit KVzip score was **33.22**. [DFvD pressed again](https://openreview.net/forum?id=seKHg9ZiYL&noteId=ug4oYVQ1ru) on generation lengths and protection. The [authors' four-way comparison](https://openreview.net/forum?id=seKHg9ZiYL&noteId=XwhC9X5Nki) reveals a third change, with generation limits held fixed on all 6,500 RULER examples.

| Llama 16-bit KVzip, nominal 10% | Score | Change |
| --- | ---: | ---: |
| Native global allocation across layers and heads | 90.50 | — |
| Also protect the last 32 positions | 90.14 | −0.36 |
| Also equalize every head's retained count | 34.44 | −55.70 |
| Switch to the matched implementation | 33.22 | −1.22 |

This is one model and budget. The authors identify KVzip alone as undergoing this allocation switch. With equal counts, four-bit adaptation still improves 79.86 to 86.97 on a fixed keep set. That isolates an effect under the imposed rule. Its value under native global allocation remains unknown. [DFvD held the rating](https://openreview.net/forum?id=seKHg9ZiYL&noteId=a0oJqt4N9V), recommending comparisons at tolerated losses and across newer methods.

## The other four reviews

- [AHu8](https://openreview.net/forum?id=seKHg9ZiYL&noteId=oT44C6vAqv) asked what the adapter buys on real QA at fixed storage and at what cost. The [reply](https://openreview.net/forum?id=seKHg9ZiYL&noteId=xRp3MEmFHS) reports 12.3 and 45.2 GPU-hours for new Llama and Qwen3 KVzip adapters excluding scoring. At 3%, removing TREC leaves LongBench gains of 1.81 and 6.26. At 5%, Llama's gain disappears without TREC. [AHu8 raised the score from 2 to 3](https://openreview.net/forum?id=seKHg9ZiYL&noteId=rVCyAUwonm), [acknowledged by the authors](https://openreview.net/forum?id=seKHg9ZiYL&noteId=h1yx9x5G66).
- [DhmV](https://openreview.net/forum?id=seKHg9ZiYL&noteId=9wj9nwLLCS) asked whether specialization damages ordinary inference and whether training-free alternatives suffice. The [reply](https://openreview.net/forum?id=seKHg9ZiYL&noteId=eXCv8kTVfU) reports that even the new adapter raises full-cache Llama WikiText perplexity from 7.97 to 9.94. KIVI's all-position two-bit payload alone exceeds 10%, and MiKV needs a query-blind scoring policy for this use. Neither received a direct matched run.
- [KFT2](https://openreview.net/forum?id=seKHg9ZiYL&noteId=51PD2kHnD4) sought an explanation for the Qwen-only full-cache anchor and Llama's strong V-only adaptation. The [reply](https://openreview.net/forum?id=seKHg9ZiYL&noteId=hKAuSO7UwR) removes the anchor and improves compressed Qwen3 from 57.86 to 58.84 without clear general deterioration in one seed. Llama V-only recovers 61.00 versus all-projection 61.80 on one dominant multi-key family. That localizes the effect. The model difference remains unexplained, as the [follow-up](https://openreview.net/forum?id=seKHg9ZiYL&noteId=XfD5adrWzj) stresses.
- [26om](https://openreview.net/forum?id=seKHg9ZiYL&noteId=4quBF2xvWM) questioned exact bytes, seed coverage, transfer and unmatched serving quality. The [response](https://openreview.net/forum?id=seKHg9ZiYL&noteId=4ywPFyViYa) confirms most secondary selectors have one seed and the timed 8K inputs have no answer labels. [Appendix E, pp. 29–31](https://openreview.net/pdf?id=seKHg9ZiYL#page=29) gives about 31× prefix savings, **7.05× per request** including the private tail, negligible batch-one speed change and 1.91× peak throughput under load. At concurrency 64 inter-token p95 grows from 25.1 to 45.4 ms. Nine of sixteen adapted outputs diverge from batch one at high load, disappearing in a smaller batch-invariant diagnostic. Accuracy at peak load remains open.

## Where to take it

[Tables 18–20](https://openreview.net/pdf?id=seKHg9ZiYL#page=27) show synthetic KeyDiff training hurts Llama LongBench 41.74 to 31.16 while Qwen3 improves 32.46 to 34.38 at 3%. The [general reply](https://openreview.net/forum?id=seKHg9ZiYL&noteId=u2o2x7scNl) and [revision summary](https://openreview.net/forum?id=seKHg9ZiYL&noteId=xihOL5wyH1) report 11 of 12 mean improvements over frozen four-bit using KVzip and broader data. Selector and data change together, some training text overlaps evaluation documents, and the new adapters use one seed. The [chair](https://openreview.net/forum?id=seKHg9ZiYL&noteId=RpxOCvzZh3) emphasizes missing native allocation and clean transfer. The archive's manuscript ends at Table 26. Later tables here come from the discussion.

Run global versus equal-count allocation crossed with frozen versus adapted four-bit KVzip, repeating the 16-bit references at identical realized bytes. Freeze positions within each pair, remove overlapping documents and time the cheapest configuration within one and five points of full-cache quality. The interaction would tell us whether distillation recovers general reading ability or mainly compensates for a poor distribution of slots.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [AHu8](https://openreview.net/forum?id=seKHg9ZiYL&noteId=oT44C6vAqv) | 60 | substantive | Requests the adapter's value at fixed bytes on real questions and its training cost. The update gives limited detail. |
| [DFvD](https://openreview.net/forum?id=seKHg9ZiYL&noteId=frjJ9MOSln) | 70 | substantive | Challenges a specific strong KVzip cell and revisits whether the combined approach improves on existing selectors. |
| [KFT2](https://openreview.net/forum?id=seKHg9ZiYL&noteId=51PD2kHnD4) | 70 | substantive | Notices asymmetric full-cache anchoring and value-only adaptation. The follow-up separates the tests from the unexplained mechanism. |
| [DhmV](https://openreview.net/forum?id=seKHg9ZiYL&noteId=9wj9nwLLCS) | 60 | substantive | Predicts damage to routine inference from specialization and requests a training-free comparison. |
| [26om](https://openreview.net/forum?id=seKHg9ZiYL&noteId=4quBF2xvWM) | 60 | substantive | Distinguishes actual storage and serving quality from separate evidence on transfer. The authors clarify which results have one seed. |

<!-- checked pages=1-36 reviews=all discussion=all -->
