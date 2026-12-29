# Memory for Late Evidence — A Delay–Resolution Phase Law

Coverage | Paper: pp. 1–29 of 29 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 3 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=qlasgfPyOZ#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=qlasgfPyOZ) · [Chair](https://openreview.net/forum?id=qlasgfPyOZ&noteId=iKmJcwWE5A) · [Reject](https://openreview.net/forum?id=qlasgfPyOZ&noteId=BwzyJXivHK)

## How much history must survive a correct prediction?

A late sensor packet concerns an earlier hidden state. Two histories can end at the same filtering belief and still require different updates. Appendix K.4 (pp. 28–29) gives a particularly useful construction within **one** model. Choose opposite initial logits and compensate each with its own second field so both end at the same logit. Inserting a common field before the nonlinear transition generally breaks that tie. Training a one-unit GRU to preserve corrections reduces revision MAE from 1.25% to 0.68% at the highest weight, while prediction MAE rises from 0.274% to 0.650%. Pairs stay in the same split. Fresh probes distinguish what the frozen state retains.

Theorem 3 (p. 7) charges persistent bits for deterministic correction after every legal prefix, with packet validity externally maintained. In the known positive invertible, bounded, field-rich model, it gives order (K−1) min(D+1, x) x for x = log(1/ε). Conditional contraction lets the encoder keep a quantized boundary belief and a recent window (pp. 5–6, 20–21). The converse probes each timestamp separately. Recovering newer logits first yields injective response coordinates. Their volume shrinks with horizon, yet enough distinct responses survive up to order x steps (pp. 13–15). Rare unbounded evidence can defeat finite memory even at delay one (p. 5).

## The reviewers change the contract

[BiQJ](https://openreview.net/forum?id=qlasgfPyOZ&noteId=j5EadISMpZ) asks whether a shrinking proof region carries appreciable probability and requests assumptions beside each result. A positive-volume patch for each fixed delay guarantees little about typical inputs. The [reply](https://openreview.net/forum?id=qlasgfPyOZ&noteId=ZQBWjGWuF6) distinguishes allowing failed histories while requiring all continuations on the rest, from testing randomly observed queries. The latter needs coverage of recent times and informative outcomes. The quoted Theorems 9–10 and Table 2 are absent from this 29-page version. Page 9 leaves average-case memory open.

[5QpV](https://openreview.net/forum?id=qlasgfPyOZ&noteId=TxDexFLY6q) asks about small margins, finite alphabets, masks and matched implementations. Page 7 allows **finite delayed** outcomes with a rank condition, retaining rich on-time fields. With both alphabets finite and a fixed prior, a finite symbol record suffices at fixed delay for arbitrarily high accuracy. The [reply](https://openreview.net/forum?id=qlasgfPyOZ&noteId=ZL1TnHihpR) cites a mixed-case Theorem 8 and extra comparisons absent here. Slow mixing postpones savings. Exact pending-mask recovery adds order D bits (pp. 21–22, 27). The 343 versus 9,680 bytes on p. 9 compare two grids. Median packed wall time is 3.003 times the comparator on p. 23.

[pHta](https://openreview.net/forum?id=qlasgfPyOZ&noteId=8nL1873dMh) asks for basic definitions and a practical learning task. The [reply](https://openreview.net/forum?id=qlasgfPyOZ&noteId=WorASgOzrj) describes a revised sensor-fusion study with injected delays, F1 rising from 0.47035 to 0.54141, and stronger replay controls sometimes matching or beating the compact method. These results also lie outside this extraction. Page 12 discloses limited AI wording edits.

## What a simpler argument must preserve

The [chair](https://openreview.net/forum?id=qlasgfPyOZ&noteId=iKmJcwWE5A) rejects over clarity. Storing the current marginal alone misses the very distinction in the paired example. A separate caution concerns Appendix A’s equivalence claim. When packet availability differs, a history with no pending packet can agree on common continuations with both members of that pair at the same current belief. Those members disagree with each other. Fixing the pending set avoids this transitivity problem. Proposition 1 only needs pairwise separation by a common legal continuation.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [BiQJ](https://openreview.net/forum?id=qlasgfPyOZ&noteId=j5EadISMpZ) | 70 | substantive | Links the shrinking proof neighborhood to failure probability. The response cites additional theorems whose hypotheses cannot be fully checked here. |
| [5QpV](https://openreview.net/forum?id=qlasgfPyOZ&noteId=TxDexFLY6q) | 70 | substantive | Separates finite on-time fields from delayed probes and correction storage from scheduler costs. The construction already states its mixing horizon. |
| [pHta](https://openreview.net/forum?id=qlasgfPyOZ&noteId=8nL1873dMh) | 60 | mixed | Locates a notation problem before the formal setup and elicits a sensor-fusion example. Low confidence and little analysis of the converse limit the broader impact judgment. |

<!-- checked pages=1-29 reviews=all discussion=all -->
