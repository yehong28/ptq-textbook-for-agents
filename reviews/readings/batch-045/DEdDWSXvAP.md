# SpikingLLM — A Conversion-Based Method with Window Inhibition Mechanism for Spiking Large Language Models

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 21 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=DEdDWSXvAP#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=DEdDWSXvAP) · [Chair](https://openreview.net/forum?id=DEdDWSXvAP&noteId=MoFfnoX5H4) · [Reject](https://openreview.net/forum?id=DEdDWSXvAP&noteId=d0XvD4qyRP)

## What exactly does a conversion preserve?

The authors want a pretrained LLM to communicate by spikes without retraining. PrefixQuant* adds quantization after queries and softmax. Rearranging query and key positions into groups allows different scales within a head. The fixed scale becomes the firing threshold. A cached prefix contributes once, and nonlinear operators transmit changes in their outputs (pp. 4–6 and 14–15). A short window lets opposite spikes cancel before transmission.

Three effects pull in different directions on Llama-2-7B. Adding quantization raises WikiText2 perplexity from 6.22 to 11.56. Converting the latter yields 10.99 at 16 steps (Table 2, p. 7). Within that conversion, widening the window from one to four saves an estimated 1.70 to 0.94 J at a cost of 10.91 to 10.99 perplexity (Table 6, p. 9). The savings survive comparison with the 1.64 J quantized precursor only with inhibition. Tables A1–A2 (pp. 15–16) price arithmetic using circuit synthesis. Memory traffic and end-to-end latency need separate measurements.

## A test the rebuttal almost supplies

[HRjH](https://openreview.net/forum?id=DEdDWSXvAP&noteId=kKffMVMpxW) questions originality, inference time and conservation under inhibition. The authors explain [compatibility](https://openreview.net/forum?id=DEdDWSXvAP&noteId=v4KEdZktDp), [stepwise hardware execution](https://openreview.net/forum?id=DEdDWSXvAP&noteId=tbf9ZKn4uM) and [compensation after the last step](https://openreview.net/forum?id=DEdDWSXvAP&noteId=YBjQST1oDU). Try feeding Algorithm 1 (p. 14) a neuron that first fires at step 16, with a four-step window. The final scheduled emission and compensation update were at step 13. The final positive spike goes uncounted under the printed rule. This checks the pseudocode only. Publish the implementation’s flush rule and charge for the extra steps.

[4kKu](https://openreview.net/forum?id=DEdDWSXvAP&noteId=S9EpAMDkLh) asks for activation distortion, error propagation, clarity, latency and transfer. [Query error](https://openreview.net/forum?id=DEdDWSXvAP&noteId=wU7NeMzZWV) rises slightly with window size. [R4 Tables 2–4](https://openreview.net/forum?id=DEdDWSXvAP&noteId=kRw0Ps62bX) report small layer errors, yet a striking difference between best perplexity and matching the precursor. At 16 steps the four-bit model gets 10.99 for 0.94 J. It first matches the displayed 11.56 **among sampled steps** at 60 for 1.15 J, despite prose identifying 16 as equilibrium. Even equal perplexities need not imply identical token predictions. [Added factual tasks](https://openreview.net/forum?id=DEdDWSXvAP&noteId=Xth5fl9bun) track the quantized baseline closely.

## Where the contribution lies

[DZKi](https://openreview.net/forum?id=DEdDWSXvAP&noteId=T0A2j3b4b3) suspects the quantizer explains the gains over SpikeZIP-TF. The authors separate [quantizer preparation](https://openreview.net/forum?id=DEdDWSXvAP&noteId=snAFuwlIqe), [operator and inhibition comparisons](https://openreview.net/forum?id=DEdDWSXvAP&noteId=xVNZWkn1ZY), [conversion requirements](https://openreview.net/forum?id=DEdDWSXvAP&noteId=9scc3Iwmqs) and [transfer to adapted static quantizers](https://openreview.net/forum?id=DEdDWSXvAP&noteId=hu74HLYXrV). Table 4 (p. 8) supplies particular evidence for the cache operator. [mvGP](https://openreview.net/forum?id=DEdDWSXvAP&noteId=45UmMoEjUM) requests alternative quantization, additive networks and conversion controls. The [scale rationale](https://openreview.net/forum?id=DEdDWSXvAP&noteId=IpWcDLZkuD) and [conversion tests](https://openreview.net/forum?id=DEdDWSXvAP&noteId=pbQUA2CxzK) help. The [BitNet comparison](https://openreview.net/forum?id=DEdDWSXvAP&noteId=Sudg5wZDMX) mixes model lineages, training from scratch and incremental conversion costs. The [chair](https://openreview.net/forum?id=DEdDWSXvAP&noteId=MoFfnoX5H4) credits the expanded experiments while rejecting over originality and deployment. Score updates are hypothetical. Page 20 discloses author LLM assistance with spelling and grammar.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [DZKi](https://openreview.net/forum?id=DEdDWSXvAP&noteId=T0A2j3b4b3) | 60 | substantive | Names a prior ternary converter and separates inherited quantizer gains from conversion. Leaves the matching operator set open. |
| [mvGP](https://openreview.net/forum?id=DEdDWSXvAP&noteId=45UmMoEjUM) | 60 | mixed | Asks for a specific additive rival with comparable activation bits. Training and activation traffic remain different. |
| [HRjH](https://openreview.net/forum?id=DEdDWSXvAP&noteId=kKffMVMpxW) | 60 | substantive | Links the timing budget and window to a concrete equivalence question. Assumes a layerwise execution schedule the authors dispute. |
| [4kKu](https://openreview.net/forum?id=DEdDWSXvAP&noteId=S9EpAMDkLh) | 70 | substantive | Predicts magnitude drift from a changed firing schedule, then distinguishes per-operator error from depth accumulation. No direct test of the final compensation step. |

<!-- checked pages=1-20 reviews=all discussion=all -->
