# Speculative Cache Line Puncturing — Granular Memory Reduction for LLM Inference

Coverage | Paper: pp. 1–9 of 9 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 4 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=ZOZCV5K6hs#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=ZOZCV5K6hs) · [Chair](https://openreview.net/forum?id=ZOZCV5K6hs&noteId=k2PnlgA4mk) · [Reject](https://openreview.net/forum?id=ZOZCV5K6hs&noteId=sZOCNhMtMt)

## Where did the saved memory go?

Speculative decoding verifies several draft tokens together. SCLP asks whether those same attention scores can identify dispensable parts of the verifier’s history without moving the remaining tokens. Algorithm 1 (pp. 3–5) aggregates attention mass, protects the first 64 and latest 256 tokens and masks low-ranked middle positions in place. Coordinates survive rollback. So does the allocated buffer.

On Qwen2.5-7B with a 1.5B draft, Table 1 (p. 5) gives all three methods the same active cache of 31.55 MB on ShareGPT. H100 throughput falls from 66.54 tokens/s for direct generation to 35.33 for conventional speculation and 24.30 for SCLP. Peak VRAM rises from 17.65 to 17.97 to 18.05 GB. At 4k on RULER, Table 2 (p. 7) reports acceptance rising from 48.84% to 61.50% and active KV falling from 0.653 to 0.334 GB. That computes to 48.85% saved, inconsistent with the stated exact 48.21%. The Wilcoxon result below 0.001 needs its unit specified. With just five independent seed pairs the smallest exact two-sided value is 2/32.

## What the replies changed

[Xkbo](https://openreview.net/forum?id=ZOZCV5K6hs&noteId=Y7aQ9AJwT0) asks who can reuse the masked storage, whether the modified verifier still solves the task, and which comparisons and kernels actually ran. [The reply](https://openreview.net/forum?id=ZOZCV5K6hs&noteId=cHCROvdOaK) concedes unchanged allocation, reclassifies the 37-to-71 stream gain in Eq. 4 as an idealized limit and describes reclaiming fully empty 16-token pages. Half the tokens can be invalid while every page still contains live entries. Even a proportional reduction in traffic needs an implementation that skips the reads. The reply cites trade-off plots against MagicDec and PyramidKV and a broader comparison table without joint measurements of capacity, quality and service rate.

[dH6b](https://openreview.net/forum?id=ZOZCV5K6hs&noteId=B9GqCVakXb) presses on acceptance, runtime, task accuracy and shared drafting modules. [The authors](https://openreview.net/forum?id=ZOZCV5K6hs&noteId=LOiAG1vDqa) define acceptance as expected accepted tokens divided by a lookahead of five. They argue the method still applies to integrated prediction heads and separate eager runtime from isolated fused-kernel measurements. They report a perplexity change below 0.02 and more accepted proposals on RULER. Neither measures retrieval accuracy. Agreement can improve because the verifier has moved closer to the draft.

[Kefd](https://openreview.net/forum?id=ZOZCV5K6hs&noteId=ZyfHfRUZmI) initially suspects unchecked AI generation and asks for long-context competitors. [The authors](https://openreview.net/forum?id=ZOZCV5K6hs&noteId=wEF1rYVsrk) describe the comparisons, code, logs and an AI disclosure added on revised p. 9. The [revision and archive](https://openreview.net/forum?id=ZOZCV5K6hs&noteId=qo5AgqhLr4) are outside this nine-page extraction. The disclosure’s substance is unknown. Kefd reports checking code and [updates the rating](https://openreview.net/forum?id=ZOZCV5K6hs&noteId=We8rFleyJO), withdrawing the concern. Page count and figures cannot establish authorship.

## A counterexample to counting concessions

The [chair](https://openreview.net/forum?id=ZOZCV5K6hs&noteId=k2PnlgA4mk) reports that Xkbo also raised the recommendation, yet rejects. The rebuttal clarifies what each instrument measures. It also exposes the missing links. Compare fixed prompts under the original and modified verifier, measure retrieval correctness, and count reusable pages and completed requests under the same memory ceiling. A monitor of accepted proposals and active positions alone could improve even as both service and quality deteriorate.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [Xkbo](https://openreview.net/forum?id=ZOZCV5K6hs&noteId=Y7aQ9AJwT0) | 70 | substantive | Tracks the tensor through allocation and challenges both model fidelity and serving throughput. The chair reports an upgrade without a detailed reviewer explanation. |
| [dH6b](https://openreview.net/forum?id=ZOZCV5K6hs&noteId=B9GqCVakXb) | 60 | substantive | Matches speed claims to both baselines and identifies the changed verifier. Compatibility with integrated drafting remains conjectural. |
| [Kefd](https://openreview.net/forum?id=ZOZCV5K6hs&noteId=ZyfHfRUZmI) | 70 | mixed | Reports examining supplementary code and retracts an AI concern. The initial speedup description conflicts with Table 1 and no independent timing is supplied. |

<!-- checked pages=1-9 reviews=all discussion=all -->
