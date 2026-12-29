# UNISPIKE — Boosting the Performance of Spiking Neural Networks with Hybrid Training

Coverage | Paper: pp. 1–21 of 21 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 14 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=IsoNXwco3c#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=IsoNXwco3c) · [Chair](https://openreview.net/forum?id=IsoNXwco3c&noteId=e1QxfMnQfg) · [Reject](https://openreview.net/forum?id=IsoNXwco3c&noteId=nA9mBr3Qsr)

## When can a converted neuron catch up?

UniSpike trains a conventional Transformer whose elementwise affine clips take the roles of softmax, LayerNorm and GeLU. The authors want addition-only synaptic operations and an output at each step. After quantization-aware training, signed spiking neurons track cumulative counts and the network is fine-tuned by backpropagation through time (pp. 2–6, 14–17). On ImageNet the four-step model reaches 80.81% against 80.00% for SDFormer V2 with 66.5M versus 55.4M parameters (Table 3, p. 7). The training schedule has 300, 40 and 10 epochs. Figure text overlaps the derivation on pp. 6 and 14 in the extraction.

## Make the order of arrival matter

[qtXE](https://openreview.net/forum?id=IsoNXwco3c&noteId=gJt77UM4B0) tests Equations 5–8 with two inputs of equal total charge. Four increments of 0.7 can yield three spikes under the reviewer’s rounding convention. Sending 2.8 in the last step leaves time for just one. The [authors’ conversion trace](https://openreview.net/forum?id=IsoNXwco3c&noteId=Ww92fzhka4) shows why accuracy alone could conceal this failure. At step 8 the converted network already gets 80.9% against 81.6% for the quantized model. Mean output L1 error on 1,000 images is still 241.13. It falls below 0.00001 at step 42. The [reviewer follows up](https://openreview.net/forum?id=IsoNXwco3c&noteId=FMQBSWH3Uh) that eventual equivalence cannot establish a good four-step initialization. The [authors concede the scheduling problem](https://openreview.net/forum?id=IsoNXwco3c&noteId=Vp8qkNYOav) and defend four steps as capacity under ideal timing. Their integer range −4 through 4 would give nine distinct counts, leaving the ten-level description on p. 7 unclear. The [threshold reply](https://openreview.net/forum?id=IsoNXwco3c&noteId=uh8svagvRv) sets charge, voltage and quantization scale equal for normalized capacitance.

The same reviewer reconstructs roughly 240 mJ of QKFormer reads from Table 5 and Appendix A4 (pp. 8, 18–21). [Allowing five-bit shortcut activations](https://openreview.net/forum?id=IsoNXwco3c&noteId=AeexrhvTt8) drops its estimated total from 726.3 to 528.9 mJ, still above UniFormer’s 138.2. Cache reuse remains untested. The manuscript’s claim of 2.7% less than SDT-V2 conflicts with 138.2 versus 371.9 mJ, about 63% less. Both estimates exclude initial embedding.

[iMSL](https://openreview.net/forum?id=IsoNXwco3c&noteId=GwGHCu15Ze) asks what earlier hybrid training and SpikeZIP-TF leave to explain. The [neuron comparison](https://openreview.net/forum?id=IsoNXwco3c&noteId=kzSmqsCIGN), [operator and pipeline ablations](https://openreview.net/forum?id=IsoNXwco3c&noteId=1qmurDp2Nu) and [equilibrium clarification](https://openreview.net/forum?id=IsoNXwco3c&noteId=8On9DZpRCW) support a useful initialization empirically. At four steps, [direct training, conversion and hybrid training](https://openreview.net/forum?id=IsoNXwco3c&noteId=UKXoxJdTy7) score 54.3%, 66.5% and 80.8% respectively. Hybrid also has the highest modeled inference cost of these three.

[bKMW](https://openreview.net/forum?id=IsoNXwco3c&noteId=PZYddwQBqI) questions why these inference constraints need hybrid training. The authors defend [compatibility at conversion](https://openreview.net/forum?id=IsoNXwco3c&noteId=hORMaAxHkB), [Transformer-specific replacements](https://openreview.net/forum?id=IsoNXwco3c&noteId=BPqUTCTWAW) and [initialization](https://openreview.net/forum?id=IsoNXwco3c&noteId=MRFXIswfaK), report [79.3% on ViT](https://openreview.net/forum?id=IsoNXwco3c&noteId=8i6oze89sG) and a [0.5-point cost after 100 ANN epochs](https://openreview.net/forum?id=IsoNXwco3c&noteId=PqOmKvVbSC). The alleged hallucinated reference is a real unrelated medical paper (p. 11), [corrected in discussion](https://openreview.net/forum?id=IsoNXwco3c&noteId=RdKC40Hn7a). Authors disclose language polishing by LLMs (p. 10).

## What the ablation still owes

The [chair](https://openreview.net/forum?id=IsoNXwco3c&noteId=e1QxfMnQfg) credits the training gain before [rejection](https://openreview.net/forum?id=IsoNXwco3c&noteId=nA9mBr3Qsr). Follow competing replacement rules all the way through conversion and fine-tuning. Compare output error and spike traffic at the deployed stopping time. Preserving pretraining accuracy addresses only the first stage.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [qtXE](https://openreview.net/forum?id=IsoNXwco3c&noteId=gJt77UM4B0) | 80 | substantive | Constructs a late-arrival counterexample, estimates activation reads independently, then accepts two answers while challenging the remaining logical inference. The schedule example gives no prevalence estimate. |
| [bKMW](https://openreview.net/forum?id=IsoNXwco3c&noteId=PZYddwQBqI) | 60 | mixed | Tracks a shortcut citation to the wrong source and separates architecture constraints from the training paradigm. Calling the reference hallucinated overstates the evidence. |
| [iMSL](https://openreview.net/forum?id=IsoNXwco3c&noteId=GwGHCu15Ze) | 70 | substantive | Connects quantization levels to the time budget and asks for three same-backbone training controls. The level count alone cannot explain the observed conversion error. |

<!-- checked pages=1-21 reviews=all discussion=all -->
