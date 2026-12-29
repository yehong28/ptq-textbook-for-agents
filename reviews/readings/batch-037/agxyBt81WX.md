# Neural Language Dynamics — Short-Horizon Stability and Dissipation of Perturbations

Coverage | Paper: pp. 1–38 of 38 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 5 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=agxyBt81WX#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=agxyBt81WX) · [Chair](https://openreview.net/forum?id=agxyBt81WX&noteId=hpxvVhxTYT) · [Reject](https://openreview.net/forum?id=agxyBt81WX&noteId=1pS0c4U9e5)

## How to reverse an apparent geometric effect

The authors observe an embedding after every token in a growing prefix. They compare 15 configurations across seven languages and fit predictors to reduced coordinates of those observations (pp. 1–7). They distinguish a fitted output process from the network's actual state. Last-token Qwen trajectories turn more sharply than independent random increments by 0.32–0.52 radians. Mean-pooled trajectories slow down. The comparison changes both checkpoint and readout. Coverage also differs. Voyage loses 68.84% of Japanese documents in the tokenizer round trip (pp. 13–14).

[8iPA](https://openreview.net/forum?id=agxyBt81WX&noteId=0Zobqjo4ZY) asks what happens with independent *states*. Two consecutive differences contain the middle state with opposite signs. For independent isotropic states of similar norm in high dimension the cosine approaches −1/2. A typical turn is already 120°, a 0.524-radian excess over independent increments. The [authors’ permutation check](https://openreview.net/forum?id=agxyBt81WX&noteId=GcqdOlqTbQ) gives 2.07–2.12 radians against observed 1.93–2.06. The trajectories look straighter under this comparison. A running average mechanically shrinks increments like 1/t. The response reproduces much of the speed profile this way, compares readouts on identical Qwen checkpoints and adds BGE-M3’s native CLS representation. The readout effect on angle deviation is much smaller for BGE-M3 than for Qwen.

## Which finding survives the stronger null?

The predictive gate admits 267 of 280 shards, including eight-step errors rounded to 1.000 (Table 9, pp. 21–26). Ordinary autoregressive mean reversion can pass. The [reply](https://openreview.net/forum?id=agxyBt81WX&noteId=T0kLq6Nj35) confirms separate selection and evaluation data and reports only 0.528 versus 0.533 error against the training mean for last-token Qwen Base on FLORES. Many small improvements can coexist with weak predictive value.

8iPA also catches a population mismatch. The English FineWeb radii 0.942, 0.957 and 0.959 (Table 10, pp. 26–27) give 17–24 tokens for decay by a factor of e. The authors withdraw the comparison of a multilingual timescale to English perturbation half-lives. Even the units need conversion. Distinct slow and fast modes remain a hypothesis.

The paired intervention survives. Replace one token, supply 64 shared tokens, then allow both branches to generate with coupled randomness. At anchor 256 on Qwen3-4B-Base, plausible replacements give median separation 2.298 at release and 120.388 late in generation across 28 usable documents (Tables 4–5, pp. 8–9 and 12, pp. 36–38). Under continued common input the [new check](https://openreview.net/forum?id=agxyBt81WX&noteId=2F5d5Yusk0) gives 0.15 of first-shared-token separation at step eight. Next-token KL falls from 0.97 at step one to 0.004 at step 15. Small local distribution changes can still lead to different generated paths.

## What follows for capability?

[EXxo](https://openreview.net/forum?id=agxyBt81WX&noteId=sRY77BWVw4) asks what goes beyond prior trajectory and attractor studies. The [response](https://openreview.net/forum?id=agxyBt81WX&noteId=v5cfrFxkmj) distinguishes tasks and readouts, then omits Voyage from the rank comparison because it ranked poorly. [EXxo](https://openreview.net/forum?id=agxyBt81WX&noteId=qzwLzKlPLD) sees little capability evidence and suggests manipulating the statistic during training. [yEw8](https://openreview.net/forum?id=agxyBt81WX&noteId=OOQpMm5aJ3) flags obscure AI-assisted exposition, missing empirical plots and unclear implications. The [authors](https://openreview.net/forum?id=agxyBt81WX&noteId=MF8tWORozV) describe new figures beyond this archive. Their extrapolation to chatbot typo robustness exceeds the forced-suffix test. Page 10 discloses AI help with code, experiments, literature and writing. The [chair](https://openreview.net/forum?id=agxyBt81WX&noteId=hpxvVhxTYT) cites measurement, clarity and prior-work problems in rejecting, explicitly flagging the quantization label in the submission summary as erroneous.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [8iPA](https://openreview.net/forum?id=agxyBt81WX&noteId=0Zobqjo4ZY) | 80 | substantive | Derives a competing angular null, checks timescales against individual rows and proposes a normalization that isolates the shared suffix. The evidence comes from calculations and the authors’ reruns. |
| [EXxo](https://openreview.net/forum?id=agxyBt81WX&noteId=sRY77BWVw4) | 70 | substantive | Revisits the capability comparison after rebuttal and proposes changing the fitted statistic during training. The suggested causal link remains untested. |
| [yEw8](https://openreview.net/forum?id=agxyBt81WX&noteId=OOQpMm5aJ3) | 50 | mixed | Identifies a concrete readability problem and missing result figures and raises concern about AI-assisted presentation. Offers little analysis of why the geometric effects arise. |

<!-- checked pages=1-38 reviews=all discussion=all -->
