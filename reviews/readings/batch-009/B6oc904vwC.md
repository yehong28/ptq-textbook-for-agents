# PANORAMA — Fast-Track Nearest Neighbors

Coverage | Paper: pp. 1–24 of 24 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 12 author notes and four other comments, chair report and decision. The archived manuscript ends at Appendix D, so additions to Appendices E–I are assessed from the replies

[Manuscript](https://openreview.net/pdf?id=B6oc904vwC#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=B6oc904vwC) · [Chair](https://openreview.net/forum?id=B6oc904vwC&noteId=lUUNsjClBQ) · [Reject](https://openreview.net/forum?id=B6oc904vwC&noteId=uZiApjrXD1)

## A valid bound can buy very little

PANORAMA speeds up scoring the candidates supplied by a nearest-neighbor index. It fits a principal component basis to the database, keeps every coordinate, and processes blocks in descending variance order. At each step, the squared distance accumulated so far already lower-bounds the final distance. Knowing both unread norms lets the scanner add the squared difference between them. Once the bound exceeds the worst distance in the current top ten, it can stop reading that candidate (pp. 3–5).

The guarantee covers the supplied candidates in exact arithmetic (p. 14). It cannot recover neighbors missed upstream. Graph traversal itself may change with partial scores. Reducing the correction multiplier ε below one permits false dismissals. PCA minimizes expected unread energy. The runtime model uses a representative candidate and fits a separate constant from the work already measured at each point (pp. 15–19).

## A reviewer removes just one term

[5QTo](https://openreview.net/forum?id=B6oc904vwC&noteId=4OAFoVlenR) asks for a test against prefix-only pruning with the same ordering, candidates, cutpoints, layout and kernel. The [result](https://openreview.net/forum?id=B6oc904vwC&noteId=o4W0jHdK0W) explains why a mathematical improvement can disappoint. Median ratios of the remaining norms lie between 1.00 and 1.02. Subtracting those nearly equal quantities and squaring leaves little extra pruning power. Strict mode reads 0.5–2% fewer coordinates and achieves 1.006–1.026 times the throughput. Relaxing to 0.9 gives 1.092–1.145 times, with one query’s top ten changing on GIST. A separate held-out cost test gives 20% median absolute error.

5QTo also asks which vector the product-quantized bound actually scores. The [authors](https://openreview.net/forum?id=B6oc904vwC&noteId=AJO1U5q1t3) use decoded residuals. Ordered IDs match Faiss on all tested queries, but distances differ slightly. Reserve bitwise identity for the separate RaBitQ sign-count procedure (pp. 20–22). The [resource correction](https://openreview.net/forum?id=B6oc904vwC&noteId=y6rdn6B6Ze) says Figure 2 used equal code sizes on all datasets despite Table 5 and the limitations text (pp. 9, 23). Equal codes still leave padding, transforms and auxiliary storage. The reply itself alternately excludes and includes four resident bytes per vector in its GIST accounting.

## A systems contribution survives the smaller algorithmic result

[26pJ](https://openreview.net/forum?id=B6oc904vwC&noteId=4eGSqLxSHD) asks what is new beyond existing distance comparisons, why only two main IVF-Flat settings use strict mode, and whether vectorization decided the contest. The [distinction from statistical correction](https://openreview.net/forum?id=B6oc904vwC&noteId=ClUqLdChvA) gains credibility from [strict comparisons](https://openreview.net/forum?id=B6oc904vwC&noteId=FKx2mamfux), including losses to probabilistic PDX at high text recall. The authors [add graph DDC and fixed-stream tests](https://openreview.net/forum?id=B6oc904vwC&noteId=GEgepkcddY). PCA alone gives 1.87–2.32 times raw-order throughput on text. The [symmetric builds](https://openreview.net/forum?id=B6oc904vwC&noteId=WfUCZ5FBn9) reveal the original DDC adapter accumulated scalars. Against the authors’ vectorized DDC, strict PANORAMA still leads on four wide datasets. With both scalar it ties on Large. [26pJ raises the score to weak accept](https://openreview.net/forum?id=B6oc904vwC&noteId=eSABsC7lYb) while retaining novelty concerns.

[ACsJ](https://openreview.net/forum?id=B6oc904vwC&noteId=Ac1pgL0LKL) questions terminology and rotation cost. The authors [clarify the offline fit](https://openreview.net/forum?id=B6oc904vwC&noteId=Ntbe1OXTsa), [explain the memory layout](https://openreview.net/forum?id=B6oc904vwC&noteId=iouzZpzBB9) and [measure](https://openreview.net/forum?id=B6oc904vwC&noteId=pdItVkFjCo) 38 microseconds per batched query versus 0.30 milliseconds individually on Ada. [ACsJ keeps the score](https://openreview.net/forum?id=B6oc904vwC&noteId=XqrDMYSWbE). The [chair](https://openreview.net/forum?id=B6oc904vwC&noteId=lUUNsjClBQ) rejects on limited algorithmic novelty and readability. Figure 8 (pp. 8–9) supports a different claim worth developing. Batching alone improves the GIST pointwise implementation 9.27-fold. Compare the entire system against alternatives, then isolate the mathematical contribution with the best layout shared by both.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [ACsJ](https://openreview.net/forum?id=B6oc904vwC&noteId=Ac1pgL0LKL) | 60 | mixed | The cost of a rotation matters to the comparison. Terminology and a deferred judgment give limited additional evidence. |
| [26pJ](https://openreview.net/forum?id=B6oc904vwC&noteId=4eGSqLxSHD) | 70 | substantive | Questions selective use of strict mode and whether vectorization rather than the bound explains the margin. |
| [5QTo](https://openreview.net/forum?id=B6oc904vwC&noteId=4OAFoVlenR) | 70 | substantive | Specifies a prefix-only control with the same ordering, kernel, layout and cutpoints. This isolates the extra computation. |

<!-- checked pages=1-24 reviews=all discussion=all -->
