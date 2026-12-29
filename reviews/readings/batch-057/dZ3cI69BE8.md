# FlexBCQ — Flexible Binary-coding Quantization for Large Language Models

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 5/5 | Discussion: all 35 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=dZ3cI69BE8#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=dZ3cI69BE8) · [Chair](https://openreview.net/forum?id=dZ3cI69BE8&noteId=g2HoDMyKjc) · [Reject](https://openreview.net/forum?id=dZ3cI69BE8&noteId=2Wj6kVN7iQ)

## What happens to the weights that move?

Binary coding represents each level as an offset plus a signed sum of scales. A larger set of possible levels had produced worse language models than uniform quantization. FlexBCQ transforms weights before choosing a level, allowing deliberate departures from the nearest one. Algorithm 1 combines clipping search and alternating scale and code optimization. Section 3.4 optimizes block outputs, suppressing surrogate gradients for large mapping errors and delaying code reassignment in some settings. Table 1's largest gain, 76.43 versus 73.19 on three-bit Llama-3 70B five-shot MMLU, uses reassignment **every step** (p. 7).

[xKLF](https://openreview.net/forum?id=dZ3cI69BE8&noteId=9vNHdnbZxY) asks whether Fig. 4's two panels cover the same weights. The [authors](https://openreview.net/forum?id=dZ3cI69BE8&noteId=PptmkWdp7k) chose two especially clear groups within one projection. [5RAW](https://openreview.net/forum?id=dZ3cI69BE8&noteId=XIfc0DGvzQ) asks for a model-wide histogram. [Tables 17–19](https://openreview.net/forum?id=dZ3cI69BE8&noteId=mgu4qtV1K0) show only about 4% of three-bit Llama-3 8B weights change index, but one-step moves rise from 1.89% in lower blocks to 5.76% in upper blocks. The [authors speculate](https://openreview.net/forum?id=dZ3cI69BE8&noteId=TrW0QcZXYJ) that more moves occur where error is better tolerated. An opposite explanation is compensating for accumulated upstream error. Revert equal numbers of changes in early and late blocks matched on weight displacement, then compare downstream loss with clean versus quantized upstream inputs.

5RAW also flags an implausible Mistral reference. The [correction](https://openreview.net/forum?id=dZ3cI69BE8&noteId=ZheRODJeda) changes five-shot 70.48 to 62.57 and brings back AWQ, which beats FlexBCQ on four-bit Llama-3 8B zero-shot. After [perplexity](https://openreview.net/forum?id=dZ3cI69BE8&noteId=5j3ZEvPcox) and [duration sweeps](https://openreview.net/forum?id=dZ3cI69BE8&noteId=Nn440TwWYZ) the reviewer [raises the score](https://openreview.net/forum?id=dZ3cI69BE8&noteId=fYmIuB26Uk), then [stops at borderline accept](https://openreview.net/forum?id=dZ3cI69BE8&noteId=AC86CRRlvV).

## Distribution matters even if the sample count barely moves the score

[y6hi](https://openreview.net/forum?id=dZ3cI69BE8&noteId=WaT3LKiRkO) gets a [correction to the prior-work description](https://openreview.net/forum?id=dZ3cI69BE8&noteId=xnzDZ3BPrG), an [alternating-update trace](https://openreview.net/forum?id=dZ3cI69BE8&noteId=oockNMsb9b) and [details of gradient suppression](https://openreview.net/forum?id=dZ3cI69BE8&noteId=6JnpTbUxAx). The [sample count study](https://openreview.net/forum?id=dZ3cI69BE8&noteId=XuMaVwBCSk) leaves the [corpus question](https://openreview.net/forum?id=dZ3cI69BE8&noteId=AoXISoimzQ) open. [Changing C4 to SlimPajama](https://openreview.net/forum?id=dZ3cI69BE8&noteId=7C8AU4YKBk) moves FlexBCQ from 56.91 to 57.85 and FlexRound from 56.77 to 56.00 on averaged MMLU. The difference between methods expands from 0.14 to 1.85 points. Replicate across draws before attributing this to deduplication.

## Equal codes need unequal storage

[mGfi](https://openreview.net/forum?id=dZ3cI69BE8&noteId=N4w7vtsXAs) questions the theorem and asks for a harder test. [Composition](https://openreview.net/forum?id=dZ3cI69BE8&noteId=93sCgzxtYN) folds detransformation into BCQ parameters, saving [32 bits per group](https://openreview.net/forum?id=dZ3cI69BE8&noteId=xYKka5DhgO) over the unfused design. [xKLF's accounting](https://openreview.net/forum?id=dZ3cI69BE8&noteId=pRmlYUnm3p) still gives 3.50 versus 3.25 bits per weight at group 128. [Calibration](https://openreview.net/forum?id=dZ3cI69BE8&noteId=UweVko1f9X) takes 27,306 versus 16,523 seconds. [Throughput](https://openreview.net/forum?id=dZ3cI69BE8&noteId=Vbzw1OXGNj) is inferred from prior kernels. The [two-bit result](https://openreview.net/forum?id=dZ3cI69BE8&noteId=wfgD1QmSTW) is stronger than the four-bit comparison, though 37.02 five-shot remains well below 65.02 uncompressed. [Code](https://openreview.net/forum?id=dZ3cI69BE8&noteId=yd3oGDg2um) remains unavailable in the discussion.

[xKLF's clipping question](https://openreview.net/forum?id=dZ3cI69BE8&noteId=JBidyGdQI9) prompts three variants and [clarifies the optimization unit](https://openreview.net/forum?id=dZ3cI69BE8&noteId=c8bZRj5xod). [HKka](https://openreview.net/forum?id=dZ3cI69BE8&noteId=J8T8IF7twH) obtains [threshold](https://openreview.net/forum?id=dZ3cI69BE8&noteId=cJ5hCvIs9g) and [period](https://openreview.net/forum?id=dZ3cI69BE8&noteId=G5uO8dXgV6) sweeps. The [wider use of initialization](https://openreview.net/forum?id=dZ3cI69BE8&noteId=ZPYMg0VYs8) stays prospective. The [chair](https://openreview.net/forum?id=dZ3cI69BE8&noteId=g2HoDMyKjc) cites exposition, theory and novelty but lists only four ratings. Five reviews are archived, including two sixes.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [5RAW](https://openreview.net/forum?id=dZ3cI69BE8&noteId=XIfc0DGvzQ) | 80 | substantive | Detects a model-specific numerical anomaly, challenges discarded baselines, elicits population statistics and updates explicitly. Leaves the mechanism open. |
| [y6hi](https://openreview.net/forum?id=dZ3cI69BE8&noteId=WaT3LKiRkO) | 70 | substantive | Distinguishes dataset choice from sample size over two rounds. The proposed multilingual explanation lacks a direct test. |
| [xKLF](https://openreview.net/forum?id=dZ3cI69BE8&noteId=9vNHdnbZxY) | 70 | substantive | Extracts the selection procedure for figures, corrected formulas and the metadata cost. Reverses the fixed clipping endpoint and confuses groups with blocks. |
| [mGfi](https://openreview.net/forum?id=dZ3cI69BE8&noteId=N4w7vtsXAs) | 60 | substantive | Challenges the relevance of an algebraic result and suggests two-bit tests that change the observed margin. No subsequent assessment appears. |
| [HKka](https://openreview.net/forum?id=dZ3cI69BE8&noteId=J8T8IF7twH) | 60 | mixed | Requests tuning guidelines and transfer of initialization. The gains from automatic thresholds over one fixed choice are slight. |

<!-- checked pages=1-23 reviews=all discussion=all -->
