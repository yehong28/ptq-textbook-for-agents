# Hardware-Friendly Post-Training Quantization — Input- and Output-Channelwise Scale and Offset

Coverage | Paper: pp. 1–21 of 21 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 10 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=itJj6p7ssr#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=itJj6p7ssr) · [Chair](https://openreview.net/forum?id=itJj6p7ssr&noteId=HZ71uetKCP) · [Reject](https://openreview.net/forum?id=itJj6p7ssr&noteId=my4FkKOVCc)

## How much does the new operation buy after the familiar one?

IOSO tries to compensate for distortion of products after quantizing both weights and activations. It learns three types of parameters during block reconstruction. Individual rounding decisions select integer weights. Group assignments give input channels a preset multiplier of 1 or 1 ± 1/16, implemented with shifts and additions to group sums after channel reordering. An output gain and offset fold into the existing affine operation before activation. Algorithm 1 (p. 15) holds group assignments fixed during the second, activation-calibration stage. The full protocol uses 1,024 calibration images and 35,000 iterations, about 40 minutes on a 3090 for ResNet-18 (p. 7).

Take Table 4 (p. 8) in a different order. At W2A4, ResNet-18 reaches 64.80 with rounding alone and 65.87 with only the output adjustment added. The proposed grouped input adjustment takes the latter to 65.97. The 1.17-point total gain includes only 0.10 beyond the simpler alternative. Table 9 (p. 18) shows the position of that affine operation matters. Moving it after activation drops joint quantization accuracy from 65.974 to 44.718 while barely changing weight-only accuracy.

## The hardware and novelty tests

[LRrq](https://openreview.net/forum?id=itJj6p7ssr&noteId=icYIGX93XT) asks how much resembles prior grouping and batch normalization. After an [initial rationale](https://openreview.net/forum?id=itJj6p7ssr&noteId=dvgvF7zqpw), the [reviewer presses](https://openreview.net/forum?id=itJj6p7ssr&noteId=8YKbUgKPnu) on equivalence and obtains an [explicit concession](https://openreview.net/forum?id=itJj6p7ssr&noteId=uPOJXz1yMA). Batch-norm fine-tuning can realize the output transformation. The distinctive proposal is joint block calibration with constrained input corrections. A [three-cluster RPTQ comparison](https://openreview.net/forum?id=itJj6p7ssr&noteId=I8AjGaANpw) uses one block, with 57.39 reconstruction loss at 46 seconds for IOSO versus 98.3 at 52.4 milliseconds for RPTQ. At two seconds IOSO's loss is 108.75. Budget matters.

[Zj2N](https://openreview.net/forum?id=itJj6p7ssr&noteId=RVPkMHHlDE) asks how soft assignments become shifts, what small gains justify fragmentation and whether permutation incurs latency. The [authors](https://openreview.net/forum?id=itJj6p7ssr&noteId=pnI18jP3x0) expect convergence to one group but give no rate of ambiguous assignments. Their [hardware response](https://openreview.net/forum?id=itJj6p7ssr&noteId=haGaZAbqDs) leads to a [5 to 6 update](https://openreview.net/forum?id=itJj6p7ssr&noteId=DvmQLbG42a). [J41k](https://openreview.net/forum?id=itJj6p7ssr&noteId=uA7Ss3ZqYX) requests platform and comparable costs, drawing the [same experiments](https://openreview.net/forum?id=itJj6p7ssr&noteId=ymW8PUBHhW) and a [scale-memory argument](https://openreview.net/forum?id=itJj6p7ssr&noteId=q8HujZQxc3). Keep three denominators separate.

- Table 13 (p. 21) gives 13,614,240 extra integer operations over 337,938,520 on MobileNetV2, or 4.03%. Table 5's total conflicts with this sum. The blanket 1.5% claim fails here.
- In the [synthesis breakdown](https://openreview.net/forum?id=itJj6p7ssr&noteId=fHHeTST0h2), IOSO occupies 2.37% of the new circuit. Area grows from 429,342 to 439,762 square micrometers, about 2.43% over baseline. Table 11 times one convolution.
- The indirect GPU proxy adds operations to outputs. MobileNetV2 changes from 29.94 to 34.53 ms, about 15.3% by the means. It excludes a complete deployment test of channel layout.

[yDxC](https://openreview.net/forum?id=itJj6p7ssr&noteId=488LeZI7aU) asks about optimizing misclassification and one-epoch training. The [reply](https://openreview.net/forum?id=itJj6p7ssr&noteId=o9zlMx4N2z) reports poor short calibration and at least 15,000 iterations for satisfactory results. Extra supervised fine-tuning and a matched task-loss comparison remain open. The [chair](https://openreview.net/forum?id=itJj6p7ssr&noteId=HZ71uetKCP) discounts the strongest positive review as under-supported. Replicate the output-only comparison across the models with the biggest gains before attributing them to new hardware.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [yDxC](https://openreview.net/forum?id=itJj6p7ssr&noteId=488LeZI7aU) | 50 | mixed | Asks about the proxy objective and short training. The positive assessment repeats an overhead bound contradicted by MobileNetV2 and supplies little evidence for the high rating. |
| [J41k](https://openreview.net/forum?id=itJj6p7ssr&noteId=uA7Ss3ZqYX) | 60 | substantive | Calls for device-specific costs with each accuracy figure. The demand is useful although it overlooks the operation discussion already present. |
| [Zj2N](https://openreview.net/forum?id=itJj6p7ssr&noteId=RVPkMHHlDE) | 70 | substantive | Checks whether a soft weighted mixture can be shifted and revisits the score after synthesis and GPU evidence. Neither test resolves all layout costs. |
| [LRrq](https://openreview.net/forum?id=itJj6p7ssr&noteId=icYIGX93XT) | 80 | substantive | Pursues the precise affine equivalence after a motivation-only answer and proposes a concrete regrouping control. The short comparison leaves network accuracy uncertain. |

<!-- checked pages=1-21 reviews=all discussion=all -->
