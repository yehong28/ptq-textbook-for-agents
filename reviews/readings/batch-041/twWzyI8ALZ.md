# Pushing Toward the Simplex Vertices — A Simple Remedy for Code Collapse in Smoothed Vector Quantization

Coverage | Paper: pp. 1–14 of 14 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 4 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=twWzyI8ALZ#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=twWzyI8ALZ) · [Chair](https://openreview.net/forum?id=twWzyI8ALZ&noteId=xrq75ez51O) · [Reject](https://openreview.net/forum?id=twWzyI8ALZ&noteId=Pa7GXSymQR)

## Distinguish three kinds of success

When every soft assignment is uniform, the batch mean has maximum entropy. Assigning equal numbers of tokens sharply to distinct codes yields the same mean. Only the latter approximates hard inference (Fig. 1, p. 2, Eqs. 11–12, p. 4). The authors reverse the usual nearest-neighbor question. For each code, reward its closest soft assignments in the batch using squared distance or cross-entropy to its simplex vertex (Eq. 13). Selection happens separately per GPU. With cross-entropy, one selected assignment per code per GPU often suffices despite leaving most assignments without direct regularization.

1. **Coverage.** SimVQ and this method both use every code in several configurations. Yet in the 64×64×64 condition, more than 5% of SimVQ images use at most 1% of codes (Fig. 2, p. 7). Measure frequencies within images too.
2. **Sharpness.** Table 2 (p. 6) finds individual perplexities near one for that configuration with one-neighbor cross-entropy, contrasting with thousands under mean-perplexity regularization. Eq. 13 alone cannot guarantee this for every sample. Placing K selectors at each vertex leaves the rest free for zero loss. Test how learning a common temperature (Appendix A.1, p. 12) transmits sharpness to unselected tokens.
3. **Reconstruction.** At fixed eight groups, Table 3 (p. 8) improves reconstruction FID over hard Gumbel from 2.17 to 1.57. Both achieve full marginal code use. Joint code diversity remains unmeasured.

## Which comparisons decide the claim?

[bYTW](https://openreview.net/forum?id=twWzyI8ALZ&noteId=0d62VDbNsW) asks for current anti-collapse alternatives and an objective that addresses both desiderata. [8VZU](https://openreview.net/forum?id=twWzyI8ALZ&noteId=c5PNXKHrKi) specifies matching the logits, learned temperature and training budget. The [authors’ dual-entropy control](https://openreview.net/forum?id=twWzyI8ALZ&noteId=Xju3FNibUz) also succeeds on coverage and sharpness. Authors report it never beats KNN-CE on reconstruction, without the revised table values in this archive. [Added finite scalar quantization](https://openreview.net/forum?id=twWzyI8ALZ&noteId=HOUV19qwGi) wins SSIM, PSNR and LPIPS in the grouped setting while KNN-CE wins distributional metrics. The relevant comparator depends on whether individual-image fidelity or aggregate realism is paramount.

[8VZU](https://openreview.net/forum?id=twWzyI8ALZ&noteId=c5PNXKHrKi) also calculates that grouping raises fixed-length storage from 10 to 80 bits per location. [The reply](https://openreview.net/forum?id=twWzyI8ALZ&noteId=oSEkhfe1Xl) accepts that grouping expands the budget while managing a per-device sample constraint. At constant 1,024 codes per group, total width also changes from 32 to 256. One wide group reportedly smooths poorly. Several local hard baselines collapse completely, with a batch-size explanation conjectured for SimVQ. Training success under these settings merits separate measurement from quality conditional on convergence. Across seeds and matched rate, report both.

[yWjc](https://openreview.net/forum?id=twWzyI8ALZ&noteId=nFjR5yJVEi) questions novelty, metrics, hard controls, literature, visuals, codebook sweeps, uncertainty and notation. The [reply](https://openreview.net/forum?id=twWzyI8ALZ&noteId=6pkoXTaHP1) clarifies the histograms, metric definitions, synthetic illustrations and added comparisons. It calls the larger size 8,192 while pp. 5–6 also print 8,196. [yWjc maintains rejection](https://openreview.net/forum?id=twWzyI8ALZ&noteId=F00Aod9zdW). The [AI-assisted chair synthesis](https://openreview.net/forum?id=twWzyI8ALZ&noteId=xrq75ez51O) explicitly sets aside the requested five sizes and objections to contributing a loss alone. Fair comparison against successful anti-collapse methods remains decisive. The chair reports bYTW upgraded two assessments, with no separate archived reviewer follow-up. Page 9 discloses AI readability editing and explicitly excludes translation.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [bYTW](https://openreview.net/forum?id=twWzyI8ALZ&noteId=0d62VDbNsW) | 60 | substantive | Identifies the complementary entropy control and missing functioning tokenizer alternatives. A long list leaves matching priorities open. The chair reports an assessment change without direct explanation here. |
| [8VZU](https://openreview.net/forum?id=twWzyI8ALZ&noteId=c5PNXKHrKi) | 70 | substantive | Reconstructs per-position index cost and latent width while preserving credit for the matched eight-group comparison. No follow-up addresses whether the narrowed claim suffices. |
| [yWjc](https://openreview.net/forum?id=twWzyI8ALZ&noteId=nFjR5yJVEi) | 70 | mixed | Catches missing SSIM despite the caption and returns with specific anti-collapse comparators and unresolved uncertainty. The five-size threshold has no supplied justification. |

<!-- checked pages=1-14 reviews=all discussion=all -->
