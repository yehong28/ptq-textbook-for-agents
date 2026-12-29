# Factorized Semantic IDs for Controllable Coarse-to-Fine Outfit Retrieval

Coverage | Paper: pp. 1–14, all extracted text including references, through Appendix D. Chair-reported AI notices are outside the available archive | Reviews: 3/3 | Discussion: 1/1 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · LeP7I1JSPm](https://openreview.net/pdf?id=LeP7I1JSPm) · [Reject](https://openreview.net/forum?id=LeP7I1JSPm&noteId=i8YO7cWHKn)

## Three meanings of successful control

For a partially specified outfit, can the system propose a compatible item with a chosen role and optional color code while avoiding most item scores? A Transformer trained with InfoNCE scores the query against catalog entries. Each item carries a metadata role, one of seven opaque pretrained color labels and a role-specific k-means cluster. [Eqs. 2–3](https://openreview.net/pdf?id=LeP7I1JSPm#page=4) and [§6](https://openreview.net/pdf?id=LeP7I1JSPm#page=7) clarify a subtlety obscured by the abstract. The query ranks role centroids independently of color. Their members intersect the requested partition before exact item scoring. A failed intersection prompts expansion, eventually to the full partition.

1. **Constraint satisfaction** follows from that intersection. It says nothing about whether a person recognizes the requested color.
2. **Correct-item retrieval** on 10,000 queries with the true color reaches 8.00% at eight clusters versus 8.10% exhaustive, scoring 1,032 versus 11,684 items on average. [Table 3](https://openreview.net/pdf?id=LeP7I1JSPm#page=9) calls their ratio 98.8% retention. The exhaustive score is no upper bound on target hits. Removing a distractor can push the target above rank ten, and [Table 6](https://openreview.net/pdf?id=LeP7I1JSPm#page=13) shows 104.8% for shoes.
3. **Approximation to the teacher** under six alternative colors per query reaches 88.20% overlap with exhaustive top-ten results versus 10.81% for random candidates drawn inside the same constraint. [Table 4](https://openreview.net/pdf?id=LeP7I1JSPm#page=10) clusters uncertainty by base query. Both arms obey the constraint. Their difference measures ranking information under the filter.

## What the reviews add

- [fKdZ](https://openreview.net/forum?id=LeP7I1JSPm&noteId=FOlLfkS4rZ) reduces the design to faceted search and an inverted file, traces empty results to color-blind centroid selection and asks for latency tails and throughput including gathers and retries. The risk of sparse combinations is plausible. Calling empty sets common is premature given 0.38% escalations for the one-cluster counterfactual row. [The follow-up](https://openreview.net/forum?id=LeP7I1JSPm&noteId=Gti2Z0u3fK) retains the rating. It mentions a response, but no author reply appears and the chair explicitly reports none.
- [F6FS](https://openreview.net/forum?id=LeP7I1JSPm&noteId=7dcE90QTY9) requests filtered approximate nearest-neighbor search at the same budget and asks how much control comes from the filter alone. The existing constrained random arm already isolates a useful part of this question. It cannot tell us whether a standard filtered index would rank as well.
- [QRdK](https://openreview.net/forum?id=LeP7I1JSPm&noteId=SvlMQvV28e) proposes a separate index per role and color using identical embeddings, matching quality before measuring memory, throughput and latency. The review also challenges claims about prior systems, one-dataset scope and repeated framing. The [chair](https://openreview.net/forum?id=LeP7I1JSPm&noteId=kBVxPaUdpY) accepts the candidate reduction and bases rejection on shared objections.

## A better negative control

[Table 2](https://openreview.net/pdf?id=LeP7I1JSPm#page=7) reports lower routing recall for learned codebooks. [§5](https://openreview.net/pdf?id=LeP7I1JSPm#page=6) and [Appendix A](https://openreview.net/pdf?id=LeP7I1JSPm#page=12) reveal 448 usable codes for learned methods, with 64 reserved for an empty role. The geometric allocation differs across comparisons. Match usable per-role budgets and scored items, log empty or undersized lists and measure end-to-end tails at equal overlap. The PTQ analogue is to compare actual usable code capacity after reserved entries and measure latency after indexing and reconstruction.

## AI disclosures and archive limits

[The authors](https://openreview.net/pdf?id=LeP7I1JSPm#page=11) disclose Claude assistance with implementation, evaluation, debugging, literature and prose. Separately, [the chair](https://openreview.net/forum?id=LeP7I1JSPm&noteId=kBVxPaUdpY) reports program-chair AI-use notices under all three reviews. Their contents and basis are absent from the archived thread. No conclusion about the source of the reasoning follows from that secondhand report.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer fKdZ](https://openreview.net/forum?id=LeP7I1JSPm&noteId=FOlLfkS4rZ) | 50 | substantive | Follows Eq. 2 through fallback and system costs but overstates empty-set frequency. The chair reports an AI-use notice whose basis is unavailable. |
| [Reviewer F6FS](https://openreview.net/forum?id=LeP7I1JSPm&noteId=7dcE90QTY9) | 50 | mixed | Identifies filtered search controls but overlooks what the existing constrained random arm already tests. The reported AI-use notice is unavailable. |
| [Reviewer QRdK](https://openreview.net/forum?id=LeP7I1JSPm&noteId=SvlMQvV28e) | 50 | substantive | Specifies separate partition indexes on the same embeddings and quality-matched systems measurements. The reported AI-use notice is unavailable. |

<!-- checked pages=1-14 reviews=all discussion=all -->
