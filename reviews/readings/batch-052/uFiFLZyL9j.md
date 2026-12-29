# Quantized strong lottery tickets | What would constitute success?

[Submission](https://openreview.net/pdf?id=uFiFLZyL9j#page=1) · [Rejected](https://openreview.net/forum?id=uFiFLZyL9j&noteId=yScuGZHyEG) · 23 extracted pages

[Definition 2 and Theorem 3](https://openreview.net/pdf?id=uFiFLZyL9j#page=6) ask for masks in a frozen random ReLU network, twice the depth of the target, with small output error over the unit ball. It is legitimate to study representability without training. [T44f](https://openreview.net/forum?id=uFiFLZyL9j&noteId=3v3oF2jHX1) explicitly did not check the appendix proof, yet their [distinction between training, test and imitation](https://openreview.net/forum?id=uFiFLZyL9j&noteId=SjQwpPlsFn) and [second question about independence](https://openreview.net/forum?id=uFiFLZyL9j&noteId=53GnqNUf60) elicited an unusually clear [boundary](https://openreview.net/forum?id=uFiFLZyL9j&noteId=GOFVu9GLUY). The construction gives no direct account of pruning by gradient descent. [bZyu](https://openreview.net/forum?id=uFiFLZyL9j&noteId=2SEDOuJ1Dl) could accept existence and retain a low score over reachability. [wd7Q](https://openreview.net/forum?id=uFiFLZyL9j&noteId=IfJ13TsZwa) also elicited a useful [distinction](https://openreview.net/forum?id=uFiFLZyL9j&noteId=EwPIw5xE38) between difficulty of proof and difficulty in practice.

[The added experiment](https://openreview.net/pdf?id=uFiFLZyL9j#page=21) tests one scalar target over repeated trials. The 27 minutes for a ResNet-50 in [Appendix E](https://openreview.net/pdf?id=uFiFLZyL9j#page=22) is a multiplication of per-instance time by parameter count. It is neither a timed model construction nor a test of subnetwork quality. The [chair](https://openreview.net/forum?id=uFiFLZyL9j&noteId=9SO9wWkj9G) wanted modern networks. First check what even a tiny network would need. [Pages 20–21](https://openreview.net/pdf?id=uFiFLZyL9j#page=20) use ‖Wᵢx‖ ≤ ‖x‖. Entrywise grid bounds alone permit an all-ones two-by-two matrix doubling the norm of a constant input. Also [page 9](https://openreview.net/pdf?id=uFiFLZyL9j#page=9) invokes zero tolerance where the precision in the displayed theorem divides by that tolerance. These are separate scope checks on the manuscript, not review findings or a disproof of existence. A successful large run would settle neither. The [author writing disclosure](https://openreview.net/pdf?id=uFiFLZyL9j#page=23) concerns only the manuscript.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [vn97](https://openreview.net/forum?id=uFiFLZyL9j&noteId=vIr2gPKgJ0) | 50 | mixed | Suggests tracking failure with width and depth, repeats the architecture demand and elides a change of success criterion. Little process evidence. |
| [T44f](https://openreview.net/forum?id=uFiFLZyL9j&noteId=3v3oF2jHX1) | 70 | substantive | Two evolving follow-ups separate imitation from learning. Explicit time limit on proof reading and stray digits in summary leave preparation uncertain. |
| [wd7Q](https://openreview.net/forum?id=uFiFLZyL9j&noteId=nCiT4JrqXt) | 70 | substantive | Returns with a worked alternative comparison and a sharper version of the original objection. Misses a dependence in that comparison. |
| [bZyu](https://openreview.net/forum?id=uFiFLZyL9j&noteId=rEv3ydEy4k) | 60 | substantive | Distinguishes the mask guarantee from what ordinary heuristics can find and explains a held rating. Limited direct proof assessment. |

<!-- checked pages=1-23 reviews=all discussion=all -->
