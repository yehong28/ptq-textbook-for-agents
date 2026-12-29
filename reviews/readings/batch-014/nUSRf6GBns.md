# Deconfounding and Compressing History Memory in Streaming Vision-Language-Action Policies

Coverage | Paper: pp. 1–26, all extracted text including references and appendices | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · nUSRf6GBns](https://openreview.net/pdf?id=nUSRf6GBns) · [Reject](https://openreview.net/forum?id=nUSRf6GBns&noteId=IOzcgVllXh)

## The intervention changed the experiment

In LingBot-VA, how much explicit history must survive to execute a task? [Equation 1, p. 2](https://openreview.net/pdf?id=nUSRf6GBns#page=2) defines a physical cache whose size follows the nominal attention window. On LIBERO-Long a chunk has 128 video and 16 action tokens. At window two, the pool holds 144 slots and a transient prediction write takes 128, leaving 16. [Tables 6–7, pp. 16–17](https://openreview.net/pdf?id=nUSRf6GBns#page=16) distinguish occupancy before an update from tokens a query can actually read. A block-0 trace on task 0, seed 10 finds zero historical video reads in 260 native denoising forwards. The three passes that admit committed video read the current chunk. A numerical identifier alone can mislead after a cache reset.

[Figure 1 and §3.1, p. 4](https://openreview.net/pdf?id=nUSRf6GBns#page=4) show the apparent dependence on long history. Native success falls from 97.5% to zero as the window shrinks from 30 to two. In a controlled store retaining two chunks, the window-two setting succeeds 97% of the time. At window 130 zero retained chunks fail entirely, one succeeds 99% and full retention 97%. The most recent retained representation may itself encode older observations. The operational conclusion concerns explicit slots in one trained system.

A second confound appears in a staleness test. A lag of two initially denies the policy history that lag one supplies. [Tables 9–10, p. 18](https://openreview.net/pdf?id=nUSRf6GBns#page=18) allow all policies to use immediate history for eight chunks. On the same 30 units lag-two success rises from 30% to 67%, still below 93.3% at lag one. Replacing recent values with channel means while preserving keys, positions and slot counts collapses success. This implicates content while leaving a distribution-shift explanation for some damage.

## What each review still needed

* [eKWT](https://openreview.net/forum?id=nUSRf6GBns&noteId=XWaxrCAATo) appreciated tracing, warm-up matching and pairing, then asked whether capacity can be isolated when eviction changes from individual slots to whole chunks. [Appendix A, pp. 13–14](https://openreview.net/pdf?id=nUSRf6GBns#page=13) verifies bitwise agreement for six chunks before eviction. At native window eight the attempted reproduction crosses the action-error threshold once eviction begins. Later replay checks token identities and positions for controlled arms. It leaves open the reviewer’s second question about whether the nominal window changes the effective read set under fixed retention. Hold native eviction fixed while enlarging the pool and log the admitted tokens for both windows on identical prefixes.
* [za9k](https://openreview.net/forum?id=nUSRf6GBns&noteId=spz0yLKeri) saw practical potential but wanted a clearer diagram, reasons for selecting three RoboTwin tasks, genuine long-dependence tests and a second policy. [Table 19, p. 24](https://openreview.net/pdf?id=nUSRf6GBns#page=24) finds similar code structure in three of five systems without executing them. [Table 20, p. 26](https://openreview.net/pdf?id=nUSRf6GBns#page=26) tests FastWAM weight and activation precision. Neither establishes behavioral replication. A discriminating task would hold recent observations fixed while requiring different actions from a cue shown much earlier.
* [qQQN](https://openreview.net/forum?id=nUSRf6GBns&noteId=77k96Ly8mN) asked for such benchmarks, real-world operation, novelty beyond debugging, deployment evidence and clearer figures. They questioned the auxiliary memory's target. [Appendix F, p. 25](https://openreview.net/pdf?id=nUSRf6GBns#page=25) records zero successes in four teacher attempts per offline task. [Appendix D.3, p. 23](https://openreview.net/pdf?id=nUSRf6GBns#page=23) reports a 24.5% teacher-error improvement but the closed-loop evaluation is on different tasks and both success-difference intervals include zero. First show a competent full-history policy and a reproducible short-history deficit.

## What belongs in the textbook

All three requested realized packed-cache measurements. [Tables 2–3, p. 6](https://openreview.net/pdf?id=nUSRf6GBns#page=6) compare 714.4 MiB of native history capacity against 28.5 MiB of simulated K4/V2 history. Including prediction workspace changes 25.1× to 10.3×. Actual KV remains bf16. The packed-weight measurements on p. 24 answer another question. Matching observed success on 100 paired episodes allows a difference of roughly ±3 points.

The [chair](https://openreview.net/forum?id=nUSRf6GBns&noteId=2O5zy1Q3ny) says all reviewers agreed on rejection. Archived ratings are 3, 1 and 1 with no rebuttal. Preserve that discrepancy. The reusable test is to verify what each setting changed at the moment of consumption, then repeat the rescue with the original eviction policy intact.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [eKWT](https://openreview.net/forum?id=nUSRf6GBns&noteId=XWaxrCAATo) | 70 | substantive | Notices that changing capacity also changes the unit of eviction and checks the scope of the second policy. |
| [za9k](https://openreview.net/forum?id=nUSRf6GBns&noteId=spz0yLKeri) | 60 | substantive | Challenges task selection and whether the second policy tests retention. Limited evidence of further checks. |
| [qQQN](https://openreview.net/forum?id=nUSRf6GBns&noteId=77k96Ly8mN) | 60 | substantive | Names an explicit memory benchmark and questions what auxiliary memory measures. Other requests are broad. |

<!-- checked pages=1-26 reviews=all discussion=all -->
