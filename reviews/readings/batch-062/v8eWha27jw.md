# Accelerating Federated Learning with Quick Distributed Mean Estimation

Coverage | Paper: pp. 1–34, all extracted text including references, through Appendix J.4 | Reviews: 4/4 | Discussion: 8/8 archived responses and comments, chair report and decision

[ICLR 2024 manuscript · v8eWha27jw](https://openreview.net/pdf?id=v8eWha27jw) · [Reject](https://openreview.net/forum?id=v8eWha27jw&noteId=iQMdUMUVhf)

## What the speed claim depends on

For distributed mean estimation, the server only needs the average update. [Algorithm 1, pp. 5–6](https://openreview.net/pdf?id=v8eWha27jw#page=6) applies the same random rotation at each client, rescales, transmits large coordinates exactly with their positions, and stochastically encodes the rest using levels optimized offline on a discretized truncated Gaussian. The server reconstructs rotated entries, undoes each scale, sums, then inverts once. [Algorithm 3 and Appendix G, pp. 28–30](https://openreview.net/pdf?id=v8eWha27jw#page=28) use a fast randomized Hadamard transform and additional client-specific randomness. The shared transform saves repeated inversions. Independent, conditionally unbiased rounding lets client errors cancel in expectation.

[Table 1, p. 2](https://openreview.net/pdf?id=v8eWha27jw#page=2) claims O(d log d) client work, O(nd + d log d) server work and O(1/n) normalized error for constant bits. [Figures 3–4, pp. 8–9](https://openreview.net/pdf?id=v8eWha27jw#page=8) benchmark component times and error, then smoothed Shakespeare training accuracy per round for ten clients. [Appendix J, pp. 31–34](https://openreview.net/pdf?id=v8eWha27jw#page=31) adds CIFAR, a compressor swap inside EF21 and power iteration. These show practical uses, with the remaining question of how much training time the one saved operation actually buys.

## Sort the corrections before drawing a verdict

- [fdHV](https://openreview.net/forum?id=v8eWha27jw&noteId=j6xhTFUzbZ) questioned the exclusion of entropy coding, notation, distribution and independence assumptions, exact-tail bandwidth, solver size and optimality. [The authors](https://openreview.net/forum?id=v8eWha27jw&noteId=GVUEv220YX) distinguish a linear-time but GPU-unfriendly option and the rotation-specific analyses. [Their continuation](https://openreview.net/forum?id=v8eWha27jw&noteId=PGalg0aERs) gives the offline variable counts and concedes unequal effective rates across methods. It also corrects a misreading. [Theorem 3.1, p. 6](https://openreview.net/pdf?id=v8eWha27jw#page=6) has a constant over n **plus** a dimension-dependent remainder. The Gaussian scalar comparison in [§3.5, p. 8](https://openreview.net/pdf?id=v8eWha27jw#page=8) leaves a wider gap at one bit (1.52 versus 0.35) than four (0.0098 versus 0.0082). An optimal rate in n does not establish a tight finite-bit constant.
- [umvY](https://openreview.net/forum?id=v8eWha27jw&noteId=JQT7FWRJ14) asked why use a normal distribution and what optimization costs. [The response](https://openreview.net/forum?id=v8eWha27jw&noteId=99h8agfFfs) favors one reusable dimension-independent table over fitting the precise distribution of each dimension. Exponential dependence on bit width is paid offline. A transmitted index differs from its receiver reconstruction.
- [oj6v](https://openreview.net/forum?id=v8eWha27jw&noteId=ucn4k6O5sa) doubted server decoding would matter and queried fixed p versus growing index cost. [The reply](https://openreview.net/forum?id=v8eWha27jw&noteId=JwjnZPodxQ) gives a bitmap for the asymptotic argument and explicit indices in practice. The [joint clarification](https://openreview.net/forum?id=v8eWha27jw&noteId=F5XO85IPh7) claims comparable EDEN accuracy with a stronger worst-case guarantee. Nominal extra payload is 64/512 = 0.125 bits per coordinate. [Theorem G.1, p. 29](https://openreview.net/pdf?id=v8eWha27jw#page=29) allows an expected tail up to 3.2p under RHT. Meter the realized tail and full bytes at the deployment cohort size.
- [13gx](https://openreview.net/forum?id=v8eWha27jw&noteId=KIRLkM7KPm) valued disclosure of EDEN's low-bit edge and asked for a hybrid and explicit constants. [The answer](https://openreview.net/forum?id=v8eWha27jw&noteId=ZHxkjxh7Is) explains why independent rotations would cost the shared inverse and gives numerical examples. [The follow-up](https://openreview.net/forum?id=v8eWha27jw&noteId=PAshUnIdAX) spots a loose QSGD comparator but confuses total squared error with normalized error. [The authors](https://openreview.net/forum?id=v8eWha27jw&noteId=Thu9AipMas) accept O(√d/n) for QSGD. For their method the scaled vector has squared norm d. Dividing O(d) total error by d before averaging resolves the objection.

[The chair](https://openreview.net/forum?id=v8eWha27jw&noteId=a3roR6GQsF) explicitly discounted some incorrect comments and still judged impact limited relative to simpler approaches in the [rejection](https://openreview.net/forum?id=v8eWha27jw&noteId=iQMdUMUVhf).

## What travels

Plot time to fixed quality against client count and bandwidth. Include the cheapest decoder and the closest accuracy competitor, even when they are different methods. Charge decoding to the fraction of wall time it can affect. A correct asymptotic theorem and a useful new operating point can coexist with minimal training acceleration when communication or client computation dominates.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer fdHV](https://openreview.net/forum?id=v8eWha27jw&noteId=j6xhTFUzbZ) | 70 | substantive | Reconstructs solver dimensions and spots unmatched effective rates. Misreads the additive remainder. |
| [Reviewer umvY](https://openreview.net/forum?id=v8eWha27jw&noteId=JQT7FWRJ14) | 60 | mixed | Asks a pointed distribution-design question. Confuses a transmitted message with its reconstruction. |
| [Reviewer oj6v](https://openreview.net/forum?id=v8eWha27jw&noteId=ucn4k6O5sa) | 70 | substantive | Links the index representation to the asymptotic budget and questions the bottleneck. Does not quantify server load. |
| [Reviewer 13gx](https://openreview.net/forum?id=v8eWha27jw&noteId=KIRLkM7KPm) | 80 | substantive | Returns to the appendix and external lemma and wins a comparator correction. The separate normalized-error objection misses rescaling. |

<!-- checked pages=1-34 reviews=all discussion=all -->
