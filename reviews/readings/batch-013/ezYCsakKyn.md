# Quantize the Keys, Audit the Values — Retained-State Certificates for KV-Cache Compression

Coverage | Paper: pp. 1–32 of 32 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 10 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=ezYCsakKyn#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=ezYCsakKyn) · [Chair](https://openreview.net/forum?id=ezYCsakKyn&noteId=o6P5ip392u) · [Reject](https://openreview.net/forum?id=ezYCsakKyn&noteId=6CvLL7V6A4)

## What is a guarantee worth if a simpler score makes equally good decisions?

Once exact cache entries are discarded, can a server still choose where another byte would help? The authors retain error bounds on key channels, each value’s reconstruction residual and its original norm. Theorem 1 (p. 3) splits one head’s attention error for a fixed query into a contribution from changed attention weights and a weighted sum of residual bounds. Installing another two-bit correction page changes only the latter. Its exact contribution to the *bound* is the served attention mass weighted by the drop in each token’s residual bound (Proposition 1, p. 4). Directions can cancel in the actual error. The proof covers exact arithmetic on reconstructed values. The float64 audits in Table 6 and outward rounding argument on p. 16 leave serving-kernel arithmetic outside the theorem.

Three experiments need separate readings. Fixed-cache replay with eight-bit keys gives 30–67% lower p99 attention error at equal page bytes (Table 1). Target-driven replay uses about two-thirds of a static allocation required to meet the value-bound target on **every** decision query. A p99 static comparator uses even fewer pages with more misses (Table 10). Actual packed serving uses five-bit keys and chooses pages once from 32 prompt queries. Under common token histories it cuts Qwen2.5-7B KL from 12.27 to 3.65 thousandths of a nat at 0.316× dense bytes. Its RULER advantage over uniform allocation is +0.41 points with interval [−0.14, +0.96] (Tables 16 and 4).

## Why two reviewers moved and one held

[DQBZ](https://openreview.net/forum?id=ezYCsakKyn&noteId=p5gg4kXfS4) wants a distinction from WitCert and Calver, stronger allocation comparisons, a regime where tasks deteriorate and the cost of unused pages. The authors emphasize [refinement among compressed states](https://openreview.net/forum?id=ezYCsakKyn&noteId=5iV3WEyTt2). Their [tighter-budget experiment](https://openreview.net/forum?id=ezYCsakKyn&noteId=A1qz96a8Kd) beats placement blind to page benefit on three models. DQBZ [moves to weak accept](https://openreview.net/forum?id=ezYCsakKyn&noteId=sD4lAF0z9R) despite incremental novelty, [acknowledged by the authors](https://openreview.net/forum?id=ezYCsakKyn&noteId=cjCb8bto1J).

[tqE8](https://openreview.net/forum?id=ezYCsakKyn&noteId=wsNOe7kNm2) asks for stronger rules on the same pages, a growing cache with eviction and a distinction between ranking and adequacy. The [new experiments](https://openreview.net/forum?id=ezYCsakKyn&noteId=95T8zEuHPl) swap pages every 32 steps, improving KL over static placement by factors of 1.7–2.9. The [systems reply](https://openreview.net/forum?id=ezYCsakKyn&noteId=M9KNfxvc8o) replaces the Python heap with the closed-form selector and reports 9–107 ms selection after pricing. The reviewer [raises their score](https://openreview.net/forum?id=ezYCsakKyn&noteId=OB36tdWri5), [acknowledged here](https://openreview.net/forum?id=ezYCsakKyn&noteId=PhLEJXSOCc).

[FGun](https://openreview.net/forum?id=ezYCsakKyn&noteId=HJTi3cAxJz) also asks which decision actually needs the key guarantee. The [authors confirm none](https://openreview.net/forum?id=ezYCsakKyn&noteId=MMfbUwYHPW). Even a tightened total bound remains 37–40× realized error at the median. Their [task results](https://openreview.net/forum?id=ezYCsakKyn&noteId=PhaSjoGvIh) at 0.253× show gains of 0.65, 0.86 and 1.20 points over blind placement. Yet a mean-square rate-distortion rule on the same pages gives 0.85–0.91× the proposed rule’s p99 error. On Qwen2.5-7B, certificate minus rate-distortion is −0.37 points [−0.68, −0.07]. The [summary’s](https://openreview.net/forum?id=ezYCsakKyn&noteId=LyqRuj7fOg) blanket tie obscures that result.

FGun [maintains their rating](https://openreview.net/forum?id=ezYCsakKyn&noteId=8m43tFFPi0) and [questions total costs](https://openreview.net/forum?id=ezYCsakKyn&noteId=aFsG65drrL). The [final reply](https://openreview.net/forum?id=ezYCsakKyn&noteId=RwmiflA0Hn) adds sealing to reach 3.8–4.3% step overhead and counts about 0.25× dense in pinned host memory alongside 0.28–0.34× on GPU. The 70B 128K capacity result uses the base alone after 214 seconds of packing (Table 18). These follow-up studies extend beyond the archived PDF.

## What survives

The [chair](https://openreview.net/forum?id=ezYCsakKyn&noteId=o6P5ip392u) cites the rate-distortion comparison and deployment costs in recommending [rejection](https://openreview.net/forum?id=ezYCsakKyn&noteId=6CvLL7V6A4). Exact bounds, useful rankings and superior decisions are distinct contributions. To measure the incremental value of certification, hold page ranking fixed and let the full guarantee trigger a fallback. Compare requests rescued per additional byte at matched false-alarm rates against the value term alone.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [FGun](https://openreview.net/forum?id=ezYCsakKyn&noteId=HJTi3cAxJz) | 80 | substantive | Asks exactly which choice uses the key guarantee and follows the authors’ admission through unchanged downstream measures and remaining overhead. |
| [tqE8](https://openreview.net/forum?id=ezYCsakKyn&noteId=wsNOe7kNm2) | 70 | substantive | Requests a comparison on the same pages with a growing cache and revises the judgment after the new tests. |
| [DQBZ](https://openreview.net/forum?id=ezYCsakKyn&noteId=p5gg4kXfS4) | 70 | substantive | Names specific earlier bounds and returns to what each part of the error contributes after the response. |

<!-- checked pages=1-32 reviews=all discussion=all -->
