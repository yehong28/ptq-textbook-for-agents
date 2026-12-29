# CAPQuant and the instability of good channel groupings

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and supplementary material. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 11 author replies and 5 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=0AcdxhyVou#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=0AcdxhyVou) · [Chair](https://openreview.net/forum?id=0AcdxhyVou&noteId=baLn5Xw9qa) · [Reject](https://openreview.net/forum?id=0AcdxhyVou&noteId=sjWFnxHdKx)

## What the authors set out to improve

Rotation gives a layer a new basis. Which 128 channels should then share an activation scale? On pp. 3–5, equations 1–7 replace a squared range with within-group dispersion. Every variance occurs in exactly 127 pairs per channel at this group size, so the sum of those terms cannot favor a partition. Mean differences and covariances can. The decomposition is exact for dispersion. Range is bounded by it, and the actual rounding error is a further step away. Algorithm 1 on p. 6 refines a reduced representation through swaps and skips refinement at attention inputs. Its guarantee concerns projected dispersion.

The relevant control in Table 2 on p. 8 is the same frozen checkpoint with 128-channel groups in stored order. On Llama-3-8B W4A4KV16, WikiText perplexity moves from 7.248 to 6.956 with contiguous grouping and then to 6.901 with CAPQuant. Most of the reduction precedes ordering. Table 7 on p. 23 gives a more favorable example. On Qwen3-4B with four-bit cache, ordering adds 3.1 points of strict multilingual math accuracy over grouping, with a paired interval of 1.5 to 4.8. The 16-bit cache interval includes zero. These are averages over ten languages, with Bengali excluded because strict extraction failed even at full precision.

## What the reviewers changed

- [U7SZ](https://openreview.net/forum?id=0AcdxhyVou&noteId=KgcVtGw6XV) liked the covariance argument and fusion but questioned proxy validity, calibration and architecture breadth, native decode overhead and whether to learn the order during training. The [reply](https://openreview.net/forum?id=0AcdxhyVou&noteId=boqjtcpjBg) reports median site rank correlations of 0.91–0.99 with reconstruction error, versus median 0.68 and 0.67 for ordering versus perplexity across two corpora. A single per-row scale gives the existing training objective no order signal. The [reviewer](https://openreview.net/forum?id=0AcdxhyVou&noteId=4DH3HylUzl) accepted these points, still wanting the actual INT4 format and more QuaRot tests. The [late reply](https://openreview.net/forum?id=0AcdxhyVou&noteId=GVNLLhqRAi) provided six-model QuaRot results and L40S timing. The extra prefill cost for grouping was 12.8–23.9% over per-token scaling, then 1.0–2.7% for ordering over grouping. These have different denominators. No subsequent reviewer endorsement appears.
- [YwgY](https://openreview.net/forum?id=0AcdxhyVou&noteId=2JQzsZkWhp) challenged attributing added scales to ordering, the claim of exact error modeling, one calibration draw, missing ordering baselines and scale. The [reframing](https://openreview.net/forum?id=0AcdxhyVou&noteId=sS6xYfggex) and [frozen-backend comparisons](https://openreview.net/forum?id=0AcdxhyVou&noteId=MDiDBRZOOI) address most of that. The [authors also corrected](https://openreview.net/forum?id=0AcdxhyVou&noteId=FuBd8T1H0q) the Qwen3-4B KV4 contiguous accuracy from 57.89 to 58.76. Compared with the original CAPQuant entry of 58.69 this flips the single-run ordering. Their five-seed mean of 59.02 is another estimate. The [reviewer](https://openreview.net/forum?id=0AcdxhyVou&noteId=AapgFTeYzC) still saw little zero-shot advantage, no 70B or MoE test, and no FlatQuant integration.
- [1T7K](https://openreview.net/forum?id=0AcdxhyVou&noteId=ZO3ay6bzDX) observed that the original Qwen3-4B KV16 WikiText result favored mean sorting, 14.182 versus 14.209. The [five-seed response](https://openreview.net/forum?id=0AcdxhyVou&noteId=uVw1PhVafv) reversed that comparison to 14.168 versus 14.115. It also added domain and size checks. The [reviewer](https://openreview.net/forum?id=0AcdxhyVou&noteId=BPJuAuPUWb) accepted the stronger robustness evidence and retained doubts about absolute effect size.

The [chair](https://openreview.net/forum?id=0AcdxhyVou&noteId=baLn5Xw9qa) weighed that residual benefit, acknowledging the late evidence. Table 6 on p. 22 timed simulated quantization with BF16 multiplication. Do not report that measurement as the later native run.

## What transfers

The [partition comparison](https://openreview.net/forum?id=0AcdxhyVou&noteId=CSvRKJBVmt) is stronger evidence than the five-seed mean alone. Adjusted Rand agreement was only 0.03–0.15 between two-window seeds, rising to 0.16–0.32 for eight versus 64 windows. Different groups achieved comparable quality. If the deliverable is a good checkpoint, test held-out performance. If the deliverable is a scientific claim that certain channels belong together, require evidence that the assignments recur.

## What the supplement changes

The fixed group size matters twice. Variable sizes reintroduce a variance term (§A.5, p. 14). For fixed sizes, adding zero to every group’s range leaves the dispersion ranking unchanged (§B.2, pp. 18–19). Neither result supplies a tight error estimate. At 128 channels even an exact minimizer of full dispersion has only a factor-64 bound for the ordinary squared range (§A.2, p. 13), and the rank cap can retain less than 90% of covariance energy (§B.4, pp. 19–20). The two cache settings use different transforms (§C, p. 21), so the two math intervals cannot isolate the effect of cache precision.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [U7SZ](https://openreview.net/forum?id=0AcdxhyVou&noteId=KgcVtGw6XV) | 70 | substantive | Returns to native arithmetic and architectural coverage after seeing new proxy evidence. No recorded verdict on the last timing reply. |
| [YwgY](https://openreview.net/forum?id=0AcdxhyVou&noteId=2JQzsZkWhp) | 70 | substantive | Separates the value of extra scales from the permutation and weighs a small gain against unchanged task results in follow-up. |
| [1T7K](https://openreview.net/forum?id=0AcdxhyVou&noteId=ZO3ay6bzDX) | 70 | substantive | Finds a mean-sort win in a specific cell and reconsiders its magnitude when several seeds reverse the ordering. |

<!-- checked pages=1-23 reviews=all discussion=all -->
