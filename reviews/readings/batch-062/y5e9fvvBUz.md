# PRISM — Privacy-Preserving Improved Stochastic Masking For Federated Generative Models

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 5/5 | Discussion: all 19 author replies and 7 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=y5e9fvvBUz#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=y5e9fvvBUz) · [Chair](https://openreview.net/forum?id=y5e9fvvBUz&noteId=tHCzl3n0nq) · [Reject](https://openreview.net/forum?id=y5e9fvvBUz&noteId=ZA9jwIR0EB)

## What does sending a bit buy?

Ten clients share a randomly initialized generator whose weights have one sign bit and a common magnitude per layer. Clients learn scores by matching moments of real and generated images in a pretrained VGG feature space. Each sends Bernoulli masks to the server, which aggregates them and returns real-valued scores. The hybrid sends scores for selected layers. Table 1 on p. 6 shows a real tradeoff under IID partitioning. Going from masks to the 70% hybrid raises the reported upload per round from 5.75 to 9.6 MB and improves MNIST FID from 8.778 to 4.6893. The privacy checkmarks beside those figures require separate scrutiny.

## The objections change the experiment itself

[pni9](https://openreview.net/forum?id=y5e9fvvBUz&noteId=prxAthH82B) identifies the masking and communication scheme as FedPM and asks which mechanism already guarantees privacy before anyone invokes amplification. [The authors defend the new name](https://openreview.net/forum?id=y5e9fvvBUz&noteId=BWWm1WqRpX) via [the hybrid strategy and generative loss](https://openreview.net/forum?id=y5e9fvvBUz&noteId=xd4BmI78gH). The [follow-up](https://openreview.net/forum?id=y5e9fvvBUz&noteId=bJlr4TpMS2) leaves room for a valuable adaptation but asks where the amplification bound actually improves. [The response](https://openreview.net/forum?id=y5e9fvvBUz&noteId=z4Gdg1cokf) still blurs preservation and improvement.

[xZ6u](https://openreview.net/forum?id=y5e9fvvBUz&noteId=NylCIkPhUQ) points out that sampling probabilities depend on private data. [The revision](https://openreview.net/forum?id=y5e9fvvBUz&noteId=CHqNRaUkac) adds Gaussian noise to probabilities before clipping and sampling. After [a challenge to ε = 50](https://openreview.net/forum?id=y5e9fvvBUz&noteId=gJzrG79WlH), [the authors report ε = 9.8](https://openreview.net/forum?id=y5e9fvvBUz&noteId=6y8bKKcdzd). At δ = 10⁻⁵ the IID MNIST FID becomes 59.4503 (Table 6). The original 8.778 cannot represent this operating point. [Where is the Gaussian cost?](https://openreview.net/forum?id=y5e9fvvBUz&noteId=yANMZwED3u) The [answer](https://openreview.net/forum?id=y5e9fvvBUz&noteId=GbHMeRIYph) and [reviewer clarification](https://openreview.net/forum?id=y5e9fvvBUz&noteId=vjNEqTpW0B) distinguish post-processing from a stronger bound. Even the authors' [illustrative dimension cutoff](https://openreview.net/forum?id=y5e9fvvBUz&noteId=EgHdcTqbJp) of 2,450 falls far below this model. Appendix A leaves the sensitivity and sampling inputs to the accountant difficult to reconstruct. Algorithm 1 as printed samples from θ after introducing a separate privatized θ̃.

[a69J](https://openreview.net/forum?id=y5e9fvvBUz&noteId=DtNicJh61w) adds the generative lottery-ticket precedent and asks to change the loss alone. [The reported failure](https://openreview.net/forum?id=y5e9fvvBUz&noteId=NHLTS1qCQV) also introduces locally trained discriminators. This tests a training recipe. It does little to isolate the objective.

[N7hx](https://openreview.net/forum?id=y5e9fvvBUz&noteId=zX53ZYNSBV) asks why the method beats trained weights and needs repeated aggregation. [The existence argument](https://openreview.net/forum?id=y5e9fvvBUz&noteId=3fq3cLoHik) cannot guarantee discovery. [The one-shot trial](https://openreview.net/forum?id=y5e9fvvBUz&noteId=XpWqHYhmeL) uses 500 local iterations, far fewer total updates than the multiround recipe. Table 8 gives CelebA FID 78.4130 versus 38.3009 across DCGAN and SNGAN. Architecture matters. [N7hx maintains rejection](https://openreview.net/forum?id=y5e9fvvBUz&noteId=pY0Ma3l52o) over the remaining privacy claims despite [additional results](https://openreview.net/forum?id=y5e9fvvBUz&noteId=AvtTCcqdbD).

[sDDa](https://openreview.net/forum?id=y5e9fvvBUz&noteId=3e5R65wej6) requests conventional uploads, privacy evidence and a stronger comparator. Following [renewed questions](https://openreview.net/forum?id=y5e9fvvBUz&noteId=a4gcZ86Ezg) and [an interim response](https://openreview.net/forum?id=y5e9fvvBUz&noteId=EHcMQ55QJy), the [updated reply](https://openreview.net/forum?id=y5e9fvvBUz&noteId=WN0ijPJXjB) reports MNIST FID 323.721 for a reduced private Multi-FLGAN versus 59.4503 for PRISM. Treating architecture or initialization as secret supplies no formal guarantee.

## What changed a year later

The [chair rejects](https://openreview.net/forum?id=y5e9fvvBUz&noteId=tHCzl3n0nq) on prior overlap and privacy. The [2025 poster](https://openreview.net/pdf?id=B9kUJuWrYC#page=8) explicitly locates FedPM, separates budgeted from unbudgeted results and adds an ablatable server update. That comparison measures added value over a working combination. It remains distinct from verifying the privacy accounting.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [pni9](https://openreview.net/forum?id=y5e9fvvBUz&noteId=prxAthH82B) | 70 | substantive | Names the nearest predecessor and presses for conditions under which amplification contributes. Does not verify the experiment's accountant. |
| [xZ6u](https://openreview.net/forum?id=y5e9fvvBUz&noteId=NylCIkPhUQ) | 80 | substantive | Pursues the changing mechanism through multiple replies and isolates the missing Gaussian cost. Does not independently reproduce a budget. |
| [a69J](https://openreview.net/forum?id=y5e9fvvBUz&noteId=DtNicJh61w) | 70 | substantive | Maps two predecessors to specific components and proposes a discriminating loss control. The authors change additional training dynamics. |
| [N7hx](https://openreview.net/forum?id=y5e9fvvBUz&noteId=zX53ZYNSBV) | 70 | substantive | Elicits fresh architecture and aggregation tests and checks the surviving table labels. One-shot comparability remains unresolved. |
| [sDDa](https://openreview.net/forum?id=y5e9fvvBUz&noteId=3e5R65wej6) | 60 | mixed | Obtains an additional baseline and asks about protection under inference. The broad request supplies no matched privacy protocol. |

<!-- checked pages=1-19 reviews=all discussion=all -->
