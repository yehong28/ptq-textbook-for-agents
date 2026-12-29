# NADA — Unlocking Fast and Accurate NVFP4 PTQ through Distortion-Aware Optimization

Coverage | Paper: pp. 1–31 of 31 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 9 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=ZYfgzNZN0r#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=ZYfgzNZN0r) · [Chair](https://openreview.net/forum?id=ZYfgzNZN0r&noteId=DLuLkQL2l7) · [Reject](https://openreview.net/forum?id=ZYfgzNZN0r&noteId=WOQilksSWO)

## Why a smaller range can hurt

A shared block scale sets the physical distance represented by one unit on the grid. In NVFP4, adjacent grid points can be half a unit apart or two units apart. A transform can shrink the scale and still move many values into larger gaps. Figure 1 (pp. 3–4) gives a concrete reversal after a Hadamard rotation, with activation mean squared error increasing from 0.0016 to 0.0046. Table 4 (p. 17) separates the operands. Micro-rotations can help weight quantization while making activation quantization worse.

NADA uses two offline decisions to leave less work for inference (§4, pp. 5–7, algorithm on p. 18). It groups channels according to estimated distortion with a shared scale, then adjusts five influential channels per block of sixteen using normalized weight and activation errors. At inference it fits the scale once by least squares with codes fixed, rounds the scale and reassigns codes. Table 10 (p. 25) gives a useful interaction. On SmolLM2-135M, three updates beat one without preprocessing. With preprocessing the ordering reverses, 22.118 versus 22.054 average perplexity. Testing the online rule in isolation would favor the wrong implementation for this pipeline.

## What the reviewers changed

[wPGY](https://openreview.net/forum?id=ZYfgzNZN0r&noteId=1N6LaWYYRl) valued the channel-ordering experiments but asked what distinguished the update from SOAR, where ScaleSearch and ScaleSweep stood and how much faster the algorithm itself was. The [authors](https://openreview.net/forum?id=ZYfgzNZN0r&noteId=maw1CSe4Hg) used a reproduction of ScaleSearch and released ScaleSweep code. The [operator test](https://openreview.net/forum?id=ZYfgzNZN0r&noteId=fYHfw8mOJo) reports 40% lower latency than Four-Over-Six at one shape. The 1.22–1.29× generation result (Table 3, p. 9) compares complete Transformers implementations. Neither comparison holds fusion constant to isolate the formula. A [request for further feedback](https://openreview.net/forum?id=ZYfgzNZN0r&noteId=HYSBrCfRXu) has no archived answer.

[KG2i](https://openreview.net/forum?id=ZYfgzNZN0r&noteId=oiTzJl8hoa) doubted the novelty and reliability of small gains. After [added comparisons](https://openreview.net/forum?id=ZYfgzNZN0r&noteId=2Ie2aVEzyX), the reviewer [held the rating](https://openreview.net/forum?id=ZYfgzNZN0r&noteId=mKBuhpoIAZ), highlighting small models. The [authors](https://openreview.net/forum?id=ZYfgzNZN0r&noteId=TbgM0uApUa) explicitly concede the estimator is shared with SOAR. They report that a weighted variant beats all four added baselines across five seeds on both Qwen3-1.7B corpora. Distinguish the standard method, whose WikiText-2 perplexity of 17.120 in Table 1 is below its five-seed mean of 17.443 (Table 17, p. 31). The revised Tables 18–29 cited in discussion fall outside this archived PDF.

[vVHt](https://openreview.net/forum?id=ZYfgzNZN0r&noteId=Lr7TMgxptI) pressed hardest on seed variation, PermuQuant and representative serving. The [new evidence](https://openreview.net/forum?id=ZYfgzNZN0r&noteId=mQWaRPWk2J) led to a [more precise question](https://openreview.net/forum?id=ZYfgzNZN0r&noteId=wP2j6NfGC5). How could a faster operator lose at large batches? The [answer](https://openreview.net/forum?id=ZYfgzNZN0r&noteId=Axi9HnN597) separates two denominators. Analytical refinement beats trying several scales. It adds work over simply taking a maximum. At batch 16 the new vLLM test gives 1,482 versus 1,604 tokens/s for RTN. The [reviewer promised an increase](https://openreview.net/forum?id=ZYfgzNZN0r&noteId=U7J8Gv8uoH) while retaining a reservation, which the [authors acknowledged](https://openreview.net/forum?id=ZYfgzNZN0r&noteId=jHDSUM8KgH).

## Read the decision and the exchange separately

The [chair](https://openreview.net/forum?id=ZYfgzNZN0r&noteId=DLuLkQL2l7) recommended rejection over shared methodology and marginal gains at scale. The claim of unanimous opposition is difficult to reconcile with vVHt’s archived 3 and the [authors’ report of weak acceptance](https://openreview.net/forum?id=ZYfgzNZN0r&noteId=tBkIpAf667). The durable scientific result is the reversal in the relationship between range and error. Test any proposed remedy against both the cheapest rule and the best search procedure at the same batch and model size.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [wPGY](https://openreview.net/forum?id=ZYfgzNZN0r&noteId=1N6LaWYYRl) | 60 | substantive | Names nearby update and scale-search methods and asks about actual timing. No subsequent verification visible. |
| [KG2i](https://openreview.net/forum?id=ZYfgzNZN0r&noteId=oiTzJl8hoa) | 60 | mixed | Questions the reliability of small improvements and revisits model scale. The broad judgment about relevance is less discriminating. |
| [vVHt](https://openreview.net/forum?id=ZYfgzNZN0r&noteId=Lr7TMgxptI) | 80 | substantive | Follows a discrepancy between operator and serving speed through multiple replies and identifies what evidence would change the recommendation. |

<!-- checked pages=1-31 reviews=all discussion=all -->
