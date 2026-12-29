# Quantizing Rhythm with Music Foundation Models

Coverage | Paper: pp. 1–22 of 22 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 16 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=IeYyISsoBe#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=IeYyISsoBe) · [Chair](https://openreview.net/forum?id=IeYyISsoBe&noteId=FRg7wYSza8) · [Accept](https://openreview.net/forum?id=IeYyISsoBe&noteId=UmwIrtBcPe)

## When a rebuttal replaces its own evidence

Here quantization means recovering musical timing. The 360M generator interleaves performance and score events using bounded future context. After teacher forcing, dropout and rollout selection, an optional retraining step uses the model’s own prior predictions (pp. 3–5, 13–15). Table 1, p. 7 gives 8.72% strict F1 against random initialization’s 3.23% with stage two matched. Stage one differs (p. 16). Beyer and Dai score 8.96%. Scale adjustment leaves just 1.5 points of the 11-point inter-onset interval advantage. This order-free measure almost ignores a lost beat (pp. 8, 17). Author AI use for coding, analysis scripts, writing and interpretive review appears on p. 10.

[Nsh9](https://openreview.net/forum?id=IeYyISsoBe&noteId=5Fm9GUIN66) asks why validation barely ranks checkpoints, why the last stage lifts the mean as the median falls, and whether beat tracking prevents drift. The [expanded tests](https://openreview.net/forum?id=IeYyISsoBe&noteId=bdWcG3zKEb) use a successor. [Four runs](https://openreview.net/forum?id=IeYyISsoBe&noteId=tto37RcHD2) put selected strict F1 at 19.89 against 19.38 over all checkpoints, with four works dominating performance. Re-anchoring helps on pop songs but hurts all tested systems on classical ATEPP. The tracker differs too.

[gY2M](https://openreview.net/forum?id=IeYyISsoBe&noteId=18b9cHNiV0) challenges cost, residual accuracy after rescaling and the third stage. Its three-run mean is 8.69% in Table 9, p. 21. [On the successor](https://openreview.net/forum?id=IeYyISsoBe&noteId=uw1u8ZmpBW), giving supervised training the same unfiltered passages barely changes its interval deficit. This test masks unmatched targets, unlike Algorithm 1. [Matched 1B pretraining](https://openreview.net/forum?id=IeYyISsoBe&noteId=NpBcY1UIeC) isolates anticipation and finds clearer gains on interval metrics than strict F1. [Rating rises](https://openreview.net/forum?id=IeYyISsoBe&noteId=oUmaE7nfRj).

[N7FD](https://openreview.net/forum?id=IeYyISsoBe&noteId=BAoVNqxkGZ) asks whether simpler postprocessing suffices and which stages matter. [Oracle scaling](https://openreview.net/forum?id=IeYyISsoBe&noteId=JzYJ6yxZaz) lifts the baseline to 11.54 against the new 19.68. [Stage three becomes optional](https://openreview.net/forum?id=IeYyISsoBe&noteId=iwPDvRZANJ) as interval gains coexist with worse scaled accuracy. [Matching adaptation compute](https://openreview.net/forum?id=IeYyISsoBe&noteId=117mDjHVSk) excludes pretraining. The [full successor](https://openreview.net/forum?id=IeYyISsoBe&noteId=t1LL63fDSC) takes 373.5 versus 49.8 seconds per recording.

[Reviewer holds](https://openreview.net/forum?id=IeYyISsoBe&noteId=6Tf7yhR9Sm) after noticing a new scaling claim. [Authors confirm replacement](https://openreview.net/forum?id=IeYyISsoBe&noteId=MA2Luhh3Sn). The [3.39B comparison](https://openreview.net/forum?id=IeYyISsoBe&noteId=wMXpuxdcai) changes timing representation and quadruples context, and the [largest runs](https://openreview.net/forum?id=IeYyISsoBe&noteId=sseE6tIggd) use more pretraining data. Fixed-size initialization tests support transfer while leaving the source of the improvement between versions unresolved. The [chair](https://openreview.net/forum?id=IeYyISsoBe&noteId=FRg7wYSza8) requests both results side by side. [Accepted](https://openreview.net/forum?id=IeYyISsoBe&noteId=UmwIrtBcPe). This record covers the original extraction and revision discussion, excluding the [separate revised manuscript](https://openreview.net/forum?id=IeYyISsoBe&noteId=wJ10q4sDRZ).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [Nsh9](https://openreview.net/forum?id=IeYyISsoBe&noteId=5Fm9GUIN66) | 70 | substantive | Connects rank instability to concentration across works and proposes a testable remedy. Overstates matching of initialization arms. |
| [gY2M](https://openreview.net/forum?id=IeYyISsoBe&noteId=18b9cHNiV0) | 70 | substantive | Separates rollout exposure from unfiltered inputs and anticipation from music pretraining. Follow-up accepts the new results without probing version changes. |
| [N7FD](https://openreview.net/forum?id=IeYyISsoBe&noteId=BAoVNqxkGZ) | 80 | substantive | Returns to the original claims after a strong replacement result and separates capacity from transfer. No further response to fixed-size controls. |

<!-- checked pages=1-22 reviews=all discussion=all -->
