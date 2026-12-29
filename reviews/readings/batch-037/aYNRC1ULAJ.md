# Generative Retrieval for Reverse Target Fishing with a Proteome-Scale Benchmark

Coverage | Paper: pp. 1–25 of 25 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=aYNRC1ULAJ#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=aYNRC1ULAJ) · [Chair](https://openreview.net/forum?id=aYNRC1ULAJ&noteId=yVXNZFBgAB) · [Reject](https://openreview.net/forum?id=aYNRC1ULAJ&noteId=Jfc0JQ2d8f)

## A benchmark claim and a causal claim need different evidence

The authors offer a benchmark with an important distinction. An item can be unmeasured, measured negative or measured positive. Full-catalogue evaluation counts recovery of recorded positives. Average precision within measured panels asks how well the same rankings discriminate among labeled entries (pp. 6–8, 13–15). A high score on the first task cannot establish the truth of a new prediction. The paper acknowledges this limit. Overall panel AP was added after inspecting the two panel types. It averages over 198 queries, separately within each seed, without changing checkpoint selection.

GenFish represents candidates with shared identifiers and learns from recorded positive associations. The motivation is that treating missing labels as negatives could suppress genuinely relevant items. Showing that a comparator suffers from this problem and showing that the proposed system wins because it solves the problem are separate claims.

## How much did the intervention explain?

[mkFe](https://openreview.net/forum?id=aYNRC1ULAJ&noteId=reuGamhrUV) puts two comparisons from Figure 4 on the same scale. On held-out queries with incomplete supervision, the contrastive baseline reaches 31.30% recall at 50. Exempting deliberately hidden positives from negative competition raises it to 33.40%. Random masking gives 31.14%. GenFish reaches 50.59%. The 2.10-point intervention is informative within one baseline. The remaining 17.19-point gap involves multiple changes. It would be unjustified to turn the two differences into a mediated fraction. Pages 23–24 clarify that only 10.83% of all training positives were hidden. Other unknown positives could remain. The near-ceiling recovery in the left panel concerns training-seen queries.

[KqAb](https://openreview.net/forum?id=aYNRC1ULAJ&noteId=48QADYEJOv) explains why the alternative still involves competition. Within a normalized distribution, raising one code’s probability leaves less mass for others. Avoiding explicit negative labels does not abolish that constraint. The reviewer also questions comparisons to heavily adapted systems, missing positive-only alternatives, and broad generalization. Of 20,431 catalogue entries, 17,564 have no positive training support (p. 13). Catalogue size says nothing about how many of those contribute to test positives. The low-similarity subgroup has only 43 queries and all three paired intervals against LigUnity include zero (p. 22). Query similarity and candidate support are different axes.

[tyM6](https://openreview.net/forum?id=aYNRC1ULAJ&noteId=AhnccWDq5c) and mkFe trace the semantic identifier idea to TIGER. tyM6 separates the contribution of the prediction rule from that of the code assignment and questions the assumed ordering. Appendix E.2 reports a 5.56-point recall-at-50 loss under a frequency-preserving permutation. That supports useful correspondence beyond frequency. It leaves open which prediction rule adds value.

## Read marginal gains by endpoint

The [chair](https://openreview.net/forum?id=aYNRC1ULAJ&noteId=yVXNZFBgAB) cites novelty, simple baselines and presentation. The nearest-neighbor gap at ten is only 0.44 points, but at fifty it is 10.09 points (Table 1). Panel AP beats LigUnity by 0.83 points overall while trailing on one tier. A blanket description of gains as marginal loses that distinction. The chair mentions added experiments unavailable in either note archive. Page 9 discloses AI aid in literature discovery, experimental design, coding, analysis, figures, tables and writing.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [mkFe](https://openreview.net/forum?id=aYNRC1ULAJ&noteId=reuGamhrUV) | 70 | substantive | Contrasts the intervention size with the system gap and checks the nearest-neighbor comparison at ten. The gap varies considerably by cutoff. |
| [KqAb](https://openreview.net/forum?id=aYNRC1ULAJ&noteId=48QADYEJOv) | 70 | substantive | Cross-checks the training-support denominator and identifies the competition that normalization preserves. Its practical effect remains unmeasured. |
| [tyM6](https://openreview.net/forum?id=aYNRC1ULAJ&noteId=AhnccWDq5c) | 60 | substantive | Separates the inherited retrieval idea from the prediction rule and challenges the interpretation of code order. The size of either contribution remains unclear. |

<!-- checked pages=1-25 reviews=all discussion=all -->
