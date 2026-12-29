# GRIK — Grouped Relevance-Integrated Key Pruning for Grouped-Query Attention LLMs

Coverage | Paper: pp. 1–29 of 29 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 14 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=JNo1goQAdN#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=JNo1goQAdN) · [Chair](https://openreview.net/forum?id=JNo1goQAdN&noteId=mAOO15m8Bc) · [Reject](https://openreview.net/forum?id=JNo1goQAdN&noteId=RjlJeys9yB)

## A layout can be right while its explanation is wrong

GRIK selects key channels once at prefill. To use one dense index map of width k per KV head, all its query heads and all compressed tokens must agree on the retained channels. Distinct size-k sets have a larger union. This statement allows other layouts to save memory (Definition 2.1, p. 3, pp. 15–16). At 40% pruning the model keeps 77 of 128 key channels and every value channel. A full-width recent window and mask bytes bring storage to 103.33 versus 128 MiB at 1,024 tokens (Table 12, p. 21). Allocator checks on pp. 28–29 cover the baseline only.

The separate research claim is how to select channels. Equation 2 (p. 4) multiplies projection norms and key energy by query energy weighted by each head’s projected output. Algorithm 1 (p. 18) revisits the weights as the mask narrows. Three reviews change what we can infer about this design.

## A baseline can rescue the method and erase its advantage

[KiiC](https://openreview.net/forum?id=JNo1goQAdN&noteId=lh8mciojDf) recognizes a special case in ThinKPress, tracks borrowed reference rows and questions why the method loses so much on RULER when LeanK prunes more aggressively. In the [rerun](https://openreview.net/forum?id=JNo1goQAdN&noteId=hP3tdjEdiL), even unpruned variable tracking scored zero. The authors’ runner omitted the official answer prefix. Fixing it and testing both methods together shrinks the 6.90–8.59 point average deficits in Table 8 to at most 0.28 in magnitude. Conversely, restoring SparK’s default mean recovery raises Qwen at budget 1,024 from 11.49 to 44.26 against GRIK’s 43.98. The [same-harness baselines](https://openreview.net/forum?id=JNo1goQAdN&noteId=Akc0Qgrt8q) also weaken GRIK’s apparent lead. The [corrected confidence analysis](https://openreview.net/forum?id=JNo1goQAdN&noteId=BR3GM3Nyly) distinguishes a significant small loss from failure of a one-point noninferiority criterion.

[ewjC](https://openreview.net/forum?id=JNo1goQAdN&noteId=SaFDFx2Hqv) notices that removing head weighting in Table 7 exactly reproduces ThinK-mean in Table 6 (p. 8). The [authors confirm](https://openreview.net/forum?id=JNo1goQAdN&noteId=BwjYnr0CfC) the row removed three components. With four refinement steps, isolating head weighting costs 0.34 points at budget 1,024. Removing key energy actually gains 0.25 against the corresponding GPU reference. [A fixed mask averaged over 40 synthetic prompts](https://openreview.net/forum?id=JNo1goQAdN&noteId=USwYW5hMsh) scores 39.81 versus 39.95 for prompt adaptation. The [full GSM8K test](https://openreview.net/forum?id=JNo1goQAdN&noteId=sVI7HRWrSU) reduces the subset gap to under a point. [Authors report a score increase](https://openreview.net/forum?id=JNo1goQAdN&noteId=VqUM8jvISS) without a separate reviewer follow-up.

[RWcS](https://openreview.net/forum?id=JNo1goQAdN&noteId=mRkhbyDlHS) distinguishes full channels after eviction from retaining every token. The [reply](https://openreview.net/forum?id=JNo1goQAdN&noteId=7VjXYQFDzU) adds PyramidKV and middle truncation. The claimed 7,950 prompt plus 512 output tokens could exceed an 8,192-token window. Actual maximum joint length remains unclear.

## Require the timed method to use the evaluated mask

[Table 5 used a fixed mask](https://openreview.net/forum?id=JNo1goQAdN&noteId=HngHwzEhlh), excluding scoring, refinement and packing. With those included on GB10 at 16K input, batch eight and 512 output tokens, 40% pruning costs 5.3% extra request time. Aligned 50% pruning saves 3.5%. The [chair](https://openreview.net/forum?id=JNo1goQAdN&noteId=mAOO15m8Bc) weighs this against the weak case for repeated adaptation before [rejection](https://openreview.net/forum?id=JNo1goQAdN&noteId=RjlJeys9yB). [Corrected equal-memory gains](https://openreview.net/forum?id=JNo1goQAdN&noteId=hP3tdjEdiL) are 0.43–0.53 points versus the submitted 1.55–1.62. Treat these budgets as approximate since 1,271 × 0.8125 already exceeds 1,024. [Revised Appendix M](https://openreview.net/forum?id=JNo1goQAdN&noteId=f1ythD1OH8) is outside the archived manuscript. Authors disclose Codex checks of assumptions, arithmetic, reported numbers, interpretation and writing (p. 10).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [ewjC](https://openreview.net/forum?id=JNo1goQAdN&noteId=SaFDFx2Hqv) | 70 | substantive | Detects the repeated baseline masquerading as a single-factor ablation and requests timing through packing. The proposed aggregation weakness largely disappears with corrected evaluation. |
| [KiiC](https://openreview.net/forum?id=JNo1goQAdN&noteId=lh8mciojDf) | 80 | substantive | Reconstructs a prior implementation as a special case, tracks benchmark provenance and isolates a default recovery mismatch. The prior discrepancy alone could not identify the missing prefix. |
| [RWcS](https://openreview.net/forum?id=JNo1goQAdN&noteId=mRkhbyDlHS) | 60 | mixed | Checks native context against benchmark lengths and catches two meanings of full cache. Requests for newer eviction methods give little guidance on which causal test matters. |

<!-- checked pages=1-29 reviews=all discussion=all -->
