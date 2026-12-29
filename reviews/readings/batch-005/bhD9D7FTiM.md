# iKVC — Inference-Time KV-Cache Correction for Quantized LLMs in Long-Horizon Tasks

Coverage | Paper: pp. 1–21 of 21 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 10 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=bhD9D7FTiM#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=bhD9D7FTiM) · [Chair](https://openreview.net/forum?id=bhD9D7FTiM&noteId=tvOuOnkR46) · [Reject](https://openreview.net/forum?id=bhD9D7FTiM&noteId=xhDSQ84haZ)

## Three different ways to spend a full-precision pass

Even with a high-precision cache, quantized weights change the keys and values written into it. The authors use a full-precision model for the whole prompt, generate K tokens with the quantized model, then recompute recent cache entries in parallel using the full model. They also sample one bonus token from that full pass (Figure 3, p. 6 and Algorithm 1, p. 18). At K = 1 roughly half the generated tokens come directly from the stronger model. This matters when crediting an accuracy gain to **repairing stored representations**.

Lemma 2 (pp. 5, 13–14) adds expected squared errors over a growing set of rows. Even a constant error in every value vector gives linear growth in this sum. With unchanged attention weights, adding the same error vector to every value changes the attention output by exactly that vector at every length. Lemma 3 gives an upper bound. Proposition 1 states the comparison at K = 1, despite a broader quantifier appearing in Eq. 33 (p. 16). Neither result establishes increasing realized downstream harm.

## Which objections did the experiments resolve?

[utzM](https://openreview.net/forum?id=bhD9D7FTiM&noteId=1HQcnw3e7h) asked how a refresh can recover an already divergent sequence. The [reply](https://openreview.net/forum?id=bhD9D7FTiM&noteId=8dYq3i42Ol) clarifies that recomputation uses the realized prefix. Earlier decisions stand, and query and feedforward errors can persist. The authors describe extending the bound to larger K in a revision. The [reviewer accepted the narrower scope](https://openreview.net/forum?id=bhD9D7FTiM&noteId=4IICV8vPvn), retaining weak rejection over the 30-question AIME evaluation, uncertainty and missing matched serving baseline.

[K2wv](https://openreview.net/forum?id=bhD9D7FTiM&noteId=yNgDZe7TpC) asked which deployment justifies a second model. The archived paper measures accuracy on an H100 and throughput with CPU offload on a 12 GB RTX 3080 Ti (pp. 19–20). Only K = 1 and 100 overlap in Figures 4 and 5 (pp. 8–9). The [reply](https://openreview.net/forum?id=bhD9D7FTiM&noteId=Zvcsz24YoP) reports aligning intervals in a revision. The [reviewer held the rating](https://openreview.net/forum?id=bhD9D7FTiM&noteId=hWUqEh28zw) because interval choice mattered. For GPTQ Qwen3-14B, the [additional sweep](https://openreview.net/forum?id=bhD9D7FTiM&noteId=zRpCePSqNy) has 64.44% without intervention, 73.33% at K = 10 and 63.33% at K = 40. Choosing the highest of several noisy estimates requires confirmation on fresh items.

[uJY8](https://openreview.net/forum?id=bhD9D7FTiM&noteId=7hFTLg1M7m) questioned credit for the bonus token and [challenged](https://openreview.net/forum?id=bhD9D7FTiM&noteId=zNqLr42hce) the [initial dismissal of speculative decoding](https://openreview.net/forum?id=bhD9D7FTiM&noteId=2kQkfcQihU). The [no-bonus test](https://openreview.net/forum?id=bhD9D7FTiM&noteId=cHRdq2TQFm) reached 70% on AIME with HQQ at K = 20 and 400 versus 57.78% for HQQ alone. Both full prompt initialization and periodic refresh remain. The [combined decoding test](https://openreview.net/forum?id=bhD9D7FTiM&noteId=sdNrreB5tr) concerns compatibility. A direct test against a strong offloaded verification system remains open.

## Late results change what the votes can tell us

Following the [chair’s reminder](https://openreview.net/forum?id=bhD9D7FTiM&noteId=oRu6owbylB) and [two](https://openreview.net/forum?id=bhD9D7FTiM&noteId=2YoaZSwWHa) [promises](https://openreview.net/forum?id=bhD9D7FTiM&noteId=BW7t3thVSm), the same BIG-Bench Extra Hard table reached [utzM](https://openreview.net/forum?id=bhD9D7FTiM&noteId=DocH3OEVhu) and [K2wv](https://openreview.net/forum?id=bhD9D7FTiM&noteId=04C3KlKww5). HQQ at K = 400 gives 24.67% at 26.710 tokens/s versus 18% at 41.195 alone and 24% at 0.621 for BF16. The [chair](https://openreview.net/forum?id=bhD9D7FTiM&noteId=tvOuOnkR46) credited these results despite incomplete reassessment and rejected over residual confounding, uncertainty and alternatives. The next control is full prompt initialization alone versus that identical initialization plus refresh, disabling bonus tokens in both, with a prespecified K and paired question-level intervals.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [utzM](https://openreview.net/forum?id=bhD9D7FTiM&noteId=1HQcnw3e7h) | 70 | substantive | Asks what refresh can recover after a divergent prefix and spells out the generation evidence that would change the assessment. |
| [K2wv](https://openreview.net/forum?id=bhD9D7FTiM&noteId=yNgDZe7TpC) | 70 | substantive | Questions the deployment requiring a second model and follows through on the hardware and offload assumptions after the reply. |
| [uJY8](https://openreview.net/forum?id=bhD9D7FTiM&noteId=7hFTLg1M7m) | 80 | substantive | Challenges bonus-token attribution and the first dismissal of speculative decoding, eliciting a no-bonus comparison. Remaining objections are explicit. |

<!-- checked pages=1-21 reviews=all discussion=all -->
