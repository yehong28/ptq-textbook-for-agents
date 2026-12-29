# Latency and Accuracy Tradeoffs in Spiking Neural Networks

Coverage | Paper: pp. 1–24, all extracted text including references and appendices. New experiments and later appendix references are attributed to the discussion | Reviews: 3/3 | Discussion: 9/9 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · liUWwWlga1](https://openreview.net/pdf?id=liUWwWlga1) · [Reject](https://openreview.net/forum?id=liUWwWlga1&noteId=Qwe1wLRozj)

## Two kinds of waiting

Falcon asks when a converted spiking network can finish earlier than a bit-serial quantized model despite requiring more local passes for the same number of levels. With seven spike slots, a layer can start deciding after one to seven input slots. Earlier firing overlaps adjacent layers and can commit an irreversible decision before a negative contribution arrives. [Algorithm 1, pp. 3–4](https://openreview.net/pdf?id=liUWwWlga1#page=3) uses a non-leaky integrate-and-fire neuron. The proof does not automatically extend to leaky neurons, which appear alongside IF in the chair's description.

[Theorem 1 and Proposition 1, p. 5](https://openreview.net/pdf?id=liUWwWlga1#page=5) separate two claims. For a fixed current stream, each extra slot of waiting decreases the absolute final count error by zero or one. In the [two-example construction, pp. 21–22](https://openreview.net/pdf?id=liUWwWlga1#page=21), the changed layer has zero count error at every delay. Timing determines whether downstream signed currents cancel. Accuracy goes from 100% to 50% and back. This is a decisive counterexample to a universal surrogate, with no estimate of typical frequency.

[Algorithm 2 and §4.2, pp. 6–7](https://openreview.net/pdf?id=liUWwWlga1#page=6) search by validation accuracy or gain per added microsecond with gates on net rescues and the QNN latency budget. On GSC-Large, 916 schedules are examined. Balanced reaches 73.28% frozen validation accuracy against 23.64% on average for ten random placements matched in latency and delays. After 55 epochs of adaptation, [Table 4, p. 14](https://openreview.net/pdf?id=liUWwWlga1#page=14) gives 96.19% test accuracy versus 95.96% for five random placements with one training seed. These are different splits and comparison sets. The apparent leverage of placement depends strongly on the recovery budget.

## Why two reviewers moved and one held out

* [zHHb](https://openreview.net/forum?id=liUWwWlga1&noteId=NDbeOpth60) saw the familiar unevenness error, a simplified QNN and small gains after adaptation. [The response](https://openreview.net/forum?id=liUWwWlga1&noteId=ayoMUGf0i1) acknowledges that overlap with prior work and reports directly choosing delays by count error at equal latency. Accuracy-directed search leads by 0.83, 48.69 and 36.80 points across three frozen settings. That is a useful test of the practical implication of the theorem. The fully trained SSC result remains more favorable than GSC. zHHb records an increase to 3.
* [E8sv](https://openreview.net/forum?id=liUWwWlga1&noteId=UefexnXwCN) liked the matched placement controls and asked how a single vector became a whole layer, whether the QNN also gets overlap, and what happens beyond speech. [The first response](https://openreview.net/forum?id=liUWwWlga1&noteId=Wae0PSSXgo) specifies spatial replication, 10,780 logical tiles for GSC-Medium, hidden transfers, shared digital arbitration and a token-overlap comparison of 111.26 versus 122.40 µs. [Table 2, p. 8](https://openreview.net/pdf?id=liUWwWlga1#page=8) mixes hardware paradigms and cannot isolate the algorithm. On ps-MNIST the proposed model is actually slower, 1,380.02 versus 1,356.12 µs, and less accurate. [The length sweep](https://openreview.net/forum?id=liUWwWlga1&noteId=ChuKRfD9Xk) reports a shrinking 9.1% to 3.5% advantage as attention expands from about a quarter to over 80% of latency. [E8sv raised the score](https://openreview.net/forum?id=liUWwWlga1&noteId=PLavN2xnGz) after seeing the limits. [Authors acknowledged](https://openreview.net/forum?id=liUWwWlga1&noteId=TX5WtUOIMC).
* [rV6r](https://openreview.net/forum?id=liUWwWlga1&noteId=jUFSuMrzo2) recognized the energy modeling but pointed out that a conventional IF network can already be pipelined losslessly relative to its own outputs. They asked about prior synchronization work, scratch training, precision, serial weights and GPUs. [The first response](https://openreview.net/forum?id=liUWwWlga1&noteId=5GONa2rviS) describes W4A3, a four-bit attention map, and 95.67% for conventional IF trained from scratch versus 96.68% full lookahead on GSC-Medium, at 115.82 versus 252.44 µs. [The GPU discussion](https://openreview.net/forum?id=liUWwWlga1&noteId=i9uPzUoqDp) supplies no measured gain. [The reviewer](https://openreview.net/forum?id=liUWwWlga1&noteId=nJIHiQVDO6) still questioned adoption over established implementations and a four-layer break-even condition discussed in a revision. [The final response](https://openreview.net/forum?id=liUWwWlga1&noteId=CDk44Qc0nY) distinguishes a predicted crossover from a requirement to run the method.

## Textbook consequence

The [chair](https://openreview.net/forum?id=liUWwWlga1&noteId=PQgzGINn6P) accepted the local insight and doubted translation of the principal systems claim. [Section 5, p. 9](https://openreview.net/pdf?id=liUWwWlga1#page=9) separates modeled single-sample core latency from throughput. Make the competing implementation equally schedulable, vary the workload until the bottleneck changes, then measure on the target platform. A negative crossover can win a reviewer over by delimiting a mechanism. It cannot demonstrate realized speed on its own.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [E8sv](https://openreview.net/forum?id=liUWwWlga1&noteId=UefexnXwCN) | 70 | substantive | Follows the timing comparison from vector to layer and updates after overlap and transfer results. |
| [zHHb](https://openreview.net/forum?id=liUWwWlga1&noteId=NDbeOpth60) | 60 | substantive | Identifies a familiar source of error and questions the comparison after adaptation. |
| [rV6r](https://openreview.net/forum?id=liUWwWlga1&noteId=jUFSuMrzo2) | 70 | substantive | Supplies a distinct pipeline reference and explains why the remaining issue survives the reply. |

<!-- checked pages=1-24 reviews=all discussion=all -->
