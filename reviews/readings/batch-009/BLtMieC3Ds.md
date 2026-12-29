# Behavioral Capacity Certificates for Quantized Language Models

Coverage | Paper: pp. 1–43 of 43 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 17 author notes, two reviewer follow-ups, chair report and decision. Replies describe a longer revision extending beyond the archived 43 pages

[Manuscript](https://openreview.net/pdf?id=BLtMieC3Ds#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=BLtMieC3Ds) · [Chair](https://openreview.net/forum?id=BLtMieC3Ds&noteId=thPd39vbkp) · [Reject](https://openreview.net/forum?id=BLtMieC3Ds&noteId=Oq2Bv1rUBM)

## A stronger comparator can become the application

The authors charge for specifying a bounded loss function by summing prior probabilities over complete implementations that realize it. Two equally likely codes sharing that function save one bit over naming either code. For equality over a declared population, Theorem 2.1 uses a simultaneous Occam bound. Agreement only on construction data requires another step. Theorem 2.4 charges the average loss under the chosen distribution of implementations, then bounds its discrepancy from the chosen deployment on independent probes. Proposition 2.5 asks whether the complexity saving pays for both charges (pp. 2–5, 14–16). One clipped-likelihood test saves 12 bits against a threshold of 122.710 (p. 26).

The complete small decoders let different FP16 embeddings round to the same input codes at every position. This preserves logits throughout the network. On Shakespeare, the resulting bound improves over exact compressed reconstruction by 0.51–1.30%. A4 permits greater savings while A8 gives better final bounds because its measured loss is smaller (Table 10, p. 25). In contrast, SmolLM2’s 32,768 jointly editable signs at 1% continuation risk represent 0.033% of a **conditional head-sign code** (pp. 34–35).

## What would the certificate change?

[7HNQ](https://openreview.net/forum?id=BLtMieC3Ds&noteId=5YO8EKcpWr) asks whether an encoder allowed to change weights but preserve behavior can capture the gain. Proposition A.1 (p. 13) already gives the idealized answer. The [implemented encoder](https://openreview.net/forum?id=BLtMieC3Ds&noteId=jhhYr4Lp3n) recovers 98.29–99.55% of the saving in six controlled decoders. A different interval-index code even beats these bounds under a different coding distribution. The review also asks about whole-model gains, deployment choice and cost. The authors provide [threshold decisions](https://openreview.net/forum?id=BLtMieC3Ds&noteId=ZaceV9tThw), [T4 times](https://openreview.net/forum?id=BLtMieC3Ds&noteId=MJ9tffsHKZ) of 109–111 minutes per SmolLM2 domain, mostly independent confirmation, and a [GPT-2-medium comparison](https://openreview.net/forum?id=BLtMieC3Ds&noteId=2wZqiOffRe) of 8.6630 bits/token for the practical encoder against 8.6621 for BCC. [7HNQ retains weak acceptance](https://openreview.net/forum?id=BLtMieC3Ds&noteId=mMPE6NKiJl).

[K5mP](https://openreview.net/forum?id=BLtMieC3Ds&noteId=kGzMB5umwW) requests a decision attributable to aggregation, sensitivity to priors and losses, and [clearer figures](https://openreview.net/forum?id=BLtMieC3Ds&noteId=q68voOyftG). The [Llama comparison](https://openreview.net/forum?id=BLtMieC3Ds&noteId=kL7oLo3NAu) changes the selection score on the same candidate bank. At 4.0 GB, harm falls from 200 to 137 in 10,000 audit draws. A correct reference answer becoming incorrect counts once, with all questions in the denominator. Identical audit rules give upper bounds of 2.426% and 1.730%, straddling an illustrative 2% requirement. Aggregation changed the **selected model**. The independent binomial audit has no complexity term. Against the best controls, [Phi wins 10 of 18 comparisons](https://openreview.net/forum?id=BLtMieC3Ds&noteId=wlzc3Om3Fw), ties five and loses three under a prior favoring other candidates.

[P7Pp](https://openreview.net/forum?id=BLtMieC3Ds&noteId=UNZ2y84f7L) asks for transfer beyond WikiText, whole-network tests and joint precision search. [SmolLM2 tests](https://openreview.net/forum?id=BLtMieC3Ds&noteId=w5A3JVqRsp) favor margin-based edits on math and code. Qwen selectors tie at the BoolQ grid ceiling. A [separate Qwen allocation screen](https://openreview.net/forum?id=BLtMieC3Ds&noteId=HlMjZoGfrh) improves accuracy at equal budgets after 145.49 minutes of shared simulated screening. These experiments target different decisions.

## Read past the score update

[K5mP moves from clear to weak rejection](https://openreview.net/forum?id=BLtMieC3Ds&noteId=OiRuuuEcwL), distinguishing checkpoint-conditional harm from whole-model generalization. The [earlier scope limitation](https://openreview.net/forum?id=BLtMieC3Ds&noteId=751HoBxgWE) is superseded by [author addenda](https://openreview.net/forum?id=BLtMieC3Ds&noteId=J4NvZGIZTa) reporting whole-model bounds including Pythia-1.4B, 5.1506 to 5.0668 bits/token. The [revision summary](https://openreview.net/forum?id=BLtMieC3Ds&noteId=bL9e5epp5n) points beyond the archived PDF. The effective sample size supporting a multibillion-bit charge cannot be verified from the 16,384 evaluation blocks alone. The [chair](https://openreview.net/forum?id=BLtMieC3Ds&noteId=thPd39vbkp) acknowledges larger results and rejects on modest gains and sensitivity. For any proposed bound, compare against the strongest encoder allowed the same equivalences, then test separately whether it picks a better model and whether it tightens a guarantee for a fixed one.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [K5mP](https://openreview.net/forum?id=BLtMieC3Ds&noteId=kGzMB5umwW) | 70 | substantive | Asks which decision changes under aggregation and returns to the gap between the framework and full-model guarantees. |
| [7HNQ](https://openreview.net/forum?id=BLtMieC3Ds&noteId=5YO8EKcpWr) | 70 | substantive | Suggests another encoder with equivalent behavior and revisits the size of whole-model gains. An idealized construction already appears in the appendix. |
| [P7Pp](https://openreview.net/forum?id=BLtMieC3Ds&noteId=UNZ2y84f7L) | 60 | substantive | Tests whether the editing recommendation transfers to math and code and requests joint precision selection. No independent run. |

<!-- checked pages=1-43 reviews=all discussion=all -->
