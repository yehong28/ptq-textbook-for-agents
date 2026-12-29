# Specula — Lossless KV-Cache Recovery via Precision-Dual Drafting

Coverage | Paper: pp. 1–18 of 18 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 4 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=HEZO4VeU6W#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=HEZO4VeU6W) · [Chair](https://openreview.net/forum?id=HEZO4VeU6W&noteId=S9EzbMFMFx) · [Reject](https://openreview.net/forum?id=HEZO4VeU6W&noteId=1RZtfO6GGv)

## How many draft tokens survive recovery?

A decode node fails while the client waits. Its replacement already holds the weights. Specula loads and dequantizes a small INT4 checkpoint, drafts from it while the FP16 cache streams in, and verifies the draft in parallel (Algorithm 1, p. 14). Per-channel keys and per-token values give a reported 3.94× compression for the draft alone (Eqs. 4–6, p. 15). The storage system holds both states. The algorithm starts the exact stream after loading the draft, complicating the assertion on p. 3 that FP16 transfer alone bounds the cost.

The central proof (pp. 17–18) concerns the committed distribution given the FP16 verifier. Acceptance supplies the shared probability mass, and resampling supplies the deficit. This leaves two separate empirical questions. Is the verifier numerically equivalent to sequential recomputation? How useful is speculative work before verification? HumanEval exact match here measures reproduction of the reference output (pp. 5–6). Equal GSM8K scores of 74/200 at nonzero temperature (Table 5, p. 16) alone cannot validate distributional equality.

## A single rejection changes the metric

[Aj3s](https://openreview.net/forum?id=HEZO4VeU6W&noteId=DqhckH67E1) compares p. 5 to line 27 of Algorithm 1. One rejection discards the entire suffix. Even 19 matches out of 20 can leave no accepted prefix if the first token fails. The [authors](https://openreview.net/forum?id=HEZO4VeU6W&noteId=BMg6tvtzk3) withdraw the asserted bound of fewer than two expected retractions independent of length. In 50 PG-19 documents per configuration, mean rollback at 20 draft tokens on Mistral-7B is 8.5. The large HumanEval acceptance figures used corrected histories, a different exposure to error.

[2VHe](https://openreview.net/forum?id=HEZO4VeU6W&noteId=beEooid1aH) notices that Figure 5 counts later matches after the first rejection and asks for the time to a fixed number of committed tokens. The [reply](https://openreview.net/forum?id=HEZO4VeU6W&noteId=MTqtd8oIXX) switches goodput to the surviving prefix and reports reaching 64 committed tokens 5.0–9.5% sooner in four of six configurations. Across ten books apiece, the method wins on seven, eight and nine for three model–context combinations. Table 3’s original 3.0–4.4× compares provisional with committed output (p. 7). The reply gives a verification increment but no complete matched first-commit table in the note.

[gFWx](https://openreview.net/forum?id=HEZO4VeU6W&noteId=SZTa1EpaeJ) asks who can retract output, how long a bad rollback gets, and what changes under contention and unscheduled failure. The [reply](https://openreview.net/forum?id=HEZO4VeU6W&noteId=2Jqzjqodcr) describes a callback and intended delivery times. On Mistral-7B at 8K the 95th percentile rollback is 12 of 13 tokens. On Llama-3-8B at 8K contention cuts the time-to-64 advantage from 7.6% to 2.1–2.9%. The authors report 12,117/12,133 positions agree with sequential decoding. Different reduction orders matter even when verification is correct.

## Charge for the periods without failures

The [chair](https://openreview.net/forum?id=HEZO4VeU6W&noteId=S9EzbMFMFx) credits the new work but questions net value before [rejection](https://openreview.net/forum?id=HEZO4VeU6W&noteId=1RZtfO6GGv). Compare absolute time saved per failure times failure frequency with ongoing checkpoint cost. At 1,000-token intervals the paper estimates a 5–6% throughput penalty (p. 9), which has a different denominator from recovery speed. Separately measure the cost of withdrawing text for clients that display previews.

The [revision summary](https://openreview.net/forum?id=HEZO4VeU6W&noteId=XKRIXoghaB) cites new Tables 7–9 beyond the extracted submission. The authors disclose Claude assistance with proofs and language (p. 10).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [gFWx](https://openreview.net/forum?id=HEZO4VeU6W&noteId=SZTa1EpaeJ) | 70 | substantive | Links the unexpected-failure mismatch to the verifier’s assumptions and asks for tail rollbacks and contention. No workload-level break-even estimate follows. |
| [2VHe](https://openreview.net/forum?id=HEZO4VeU6W&noteId=beEooid1aH) | 70 | substantive | Traces post-rejection matches into an inflated numerator and asks for fixed committed output. The response omits the full first-commit comparison. |
| [Aj3s](https://openreview.net/forum?id=HEZO4VeU6W&noteId=DqhckH67E1) | 60 | substantive | Checks the rollback claim against the discard rule and requests actual accepted-prefix lengths. Does not pursue workload costs. |

<!-- checked pages=1-18 reviews=all discussion=all -->
