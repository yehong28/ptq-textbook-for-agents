# Binary Hyperbolic Embeddings

Coverage | Paper: pp. 1–24 of 24 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 10 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=KmdwGYbMv0#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=KmdwGYbMv0) · [Chair](https://openreview.net/forum?id=KmdwGYbMv0&noteId=eZ29qE68GJ) · [Reject](https://openreview.net/forum?id=KmdwGYbMv0&noteId=YdITa8TIcQ)

## Which ranking survives?

This PDF adds *Supervised* to the forum title. The [2024 paper](https://openreview.net/pdf?id=7QncaLObzi#page=3) argued from a piecewise approximation. Here Proposition 3.1 relates the norm mismatch of two database items to their Euclidean distance gap and a boundary margin. Proposition 3.2 assumes a binarizer preserving inner products up to proportionality. The actual pipeline learns a supervised projection towards hyperbolic class prototypes, uniformly quantizes shifted coordinates and compares corresponding bit planes by weighted Hamming distance (pp. 3–6, 19–21).

Changing weights from powers of two in 2024 to powers of four in Equation 10 still leaves cross-products between bit planes out of Equation 9. An independent check isolates this issue even without rounding. In the unit disk use three bits per coordinate. Shifted integer codes (3,2), (4,2), (2,3) represent query (−1,−3)/7 and candidates (1,−3)/7 and (−3,−1)/7. The candidates have equal norm. Squared distances are 4/49 and 8/49, so the first is closer under both real metrics. Equation 10 charges 21 for the first candidate because 011 and 100 differ everywhere. The second costs just 2. This reverses the ranking. The conditional inner-product proposition cannot certify this implementation.

## A better denominator for speed

[Fcqp](https://openreview.net/forum?id=KmdwGYbMv0&noteId=ZJMThHXlCC) asks why a search engine computes the complete inverse hyperbolic function when ordering alone matters. In the unit disk, squared Euclidean distance divided by one minus squared candidate norm suffices. [After an appeal to index size](https://openreview.net/forum?id=KmdwGYbMv0&noteId=Y8H3PWS46C), [Fcqp points out](https://openreview.net/forum?id=KmdwGYbMv0&noteId=roiz9nXKo0) that one cached FP16 norm costs two additional bytes per vector. [The final answer](https://openreview.net/forum?id=KmdwGYbMv0&noteId=z06tBGBwkI) counts an entire FP16 vector instead. Precomputation deserves a benchmark, although the reviewer’s suggested cosine alternative can lose radial information. [The cosine baseline](https://openreview.net/forum?id=KmdwGYbMv0&noteId=7BTj8zXmCl), [bit decomposition](https://openreview.net/forum?id=KmdwGYbMv0&noteId=cQk379RdQL) and [rounding clarification](https://openreview.net/forum?id=KmdwGYbMv0&noteId=63Yazdg85u) leave the [proportionality objection](https://openreview.net/forum?id=KmdwGYbMv0&noteId=vnh9frmT0O) open. The [chair](https://openreview.net/forum?id=KmdwGYbMv0&noteId=eZ29qE68GJ) cites both cost and theory alongside supervised scope in rejecting.

[dMFx](https://openreview.net/forum?id=KmdwGYbMv0&noteId=uAoYHvTMQO) distinguishes preservation of gaps in approximate search from order, asks about modern text features, quantization and speed. [The authors feed binary features to product quantization](https://openreview.net/forum?id=KmdwGYbMv0&noteId=qBAua5qyUj), [count operations](https://openreview.net/forum?id=KmdwGYbMv0&noteId=lVdpEVkHvs) and [clarify timing](https://openreview.net/forum?id=KmdwGYbMv0&noteId=w4CCUlbPsP). Exhaustive search remains exact only for the chosen score. Matched product-quantization timing remains missing.

[p8o6](https://openreview.net/forum?id=KmdwGYbMv0&noteId=IQJtCEnWCF) questions tiny mAP differences, sketching comparisons and timing. [Extra timings and a withdrawn comparison](https://openreview.net/forum?id=KmdwGYbMv0&noteId=XdX4cPu7pa) lead to a [hold](https://openreview.net/forum?id=KmdwGYbMv0&noteId=iouDgY4XH6). [sdRm](https://openreview.net/forum?id=KmdwGYbMv0&noteId=FmOoANEoI4) asks about conversion costs, figures and failures. [The authors expect weaker gains on flat data](https://openreview.net/forum?id=KmdwGYbMv0&noteId=bbG2ySC2ad). The [score holds](https://openreview.net/forum?id=KmdwGYbMv0&noteId=5sSvIgLiRc).

## What actually improved across years?

Swin backbones, uniform reporting at 50, FAISS, hashing and optimized product quantization comparisons broaden the evidence. Table 7 reproduces the earlier [QuickDraw reply](https://openreview.net/forum?id=7QncaLObzi&noteId=S353XFoQdU). Table 2's 256-bit index gives .6320 mAP versus .6344 for 256-dimensional hyperbolic features, at 1.5 versus 51 MB and .28 versus 1.11 seconds across queries excluding network time. Keep the measured storage trade-off. Measure top-neighbor overlap separately from relevance.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [dMFx](https://openreview.net/forum?id=KmdwGYbMv0&noteId=uAoYHvTMQO) | 70 | substantive | Separates distance gaps from order and asks for timing boundaries. Some of the gap argument concerns a different search regime. |
| [Fcqp](https://openreview.net/forum?id=KmdwGYbMv0&noteId=ZJMThHXlCC) | 80 | substantive | Derives a simpler ranker, revisits scalar storage and proportionality after replies, and challenges the scale extrapolation. Cosine need not preserve radial information. |
| [p8o6](https://openreview.net/forum?id=KmdwGYbMv0&noteId=IQJtCEnWCF) | 60 | mixed | Checks effect sizes against reported variability and elicits timings. The stated significance conclusion needs a test and one deviation appears mistyped. |
| [sdRm](https://openreview.net/forum?id=KmdwGYbMv0&noteId=FmOoANEoI4) | 50 | mixed | Identifies ambiguous units and asks about conversion cost. The unconditional endorsement leaves the theoretical assumptions unexamined. |

<!-- checked pages=1-24 reviews=all discussion=all -->
