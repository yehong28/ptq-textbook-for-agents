# PRISM — Privacy-Preserving Improved Stochastic Masking for Federated Generative Models

Coverage | Paper: pp. 1–24 of 24 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 19 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=B9kUJuWrYC#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=B9kUJuWrYC) · [Chair](https://openreview.net/forum?id=B9kUJuWrYC&noteId=iKjfSkfigb) · [Accept (Poster)](https://openreview.net/forum?id=B9kUJuWrYC&noteId=4whCFjdk3E)

## Give the combination a control

The [2024 rejection](https://openreview.net/forum?id=y5e9fvvBUz&noteId=tHCzl3n0nq) questioned what PRISM added to federated stochastic masking and how privacy was established. The 2025 version credits FedPM and FedMask (p. 3), separates private and ordinary runs (Tables 1–3) and adds MADA. Clients still find subnetworks of a signed random generator by matching VGG feature statistics. The server now blends successive estimates using a weight derived from Hamming distance between masks. PRISM without this moving average is a meaningful control that retains both inherited ideas.

## A useful update can have the wrong explanation

[NWco](https://openreview.net/forum?id=B9kUJuWrYC&noteId=46XKECH6dr) asks whether MADA helps heterogeneous clients specifically, what drives decay, why CelebA sometimes improves with heterogeneity and which direction of traffic shrinks. [The authors confirm](https://openreview.net/forum?id=B9kUJuWrYC&noteId=QaqwONQNYT) a fixed local rate and floating-point downloads. The 5.75 MB figure describes uploads. Count the mask and weight signs as well as layer scales for storage. [The claimed extra benefit under heterogeneity](https://openreview.net/forum?id=B9kUJuWrYC&noteId=yZOi2teLxD) holds for Fashion-MNIST and CelebA. In MNIST the FID reduction is **21.26 IID versus 15.42 non-IID** (Tables 1–2). On the Dirichlet split the Fashion-MNIST gain shrinks to 0.019 (Table 5).

[Pressed again](https://openreview.net/forum?id=B9kUJuWrYC&noteId=KNReEnkxnb), [the authors interpret λ as an adaptive server step](https://openreview.net/forum?id=B9kUJuWrYC&noteId=yQqPB7Elkb) and concede persistent drift could keep it high. [Their CelebA reply](https://openreview.net/forum?id=B9kUJuWrYC&noteId=Yjus4N39eD) repeats the MNIST row from Table 2. Use Table 5's 38.0283 for Dirichlet CelebA instead. A stable global average can conceal opposing local changes. Compare with a fixed decay schedule and measure divergence across clients before crediting drift correction. Equation 2 interpolates probabilities while Algorithm 1 interpolates scores, which also needs clarification.

[EU7U](https://openreview.net/forum?id=B9kUJuWrYC&noteId=MsCKJbPMQ1) challenges two inherited components, digit quality, seed dependence and the mismatch between ten fully participating clients and a device deployment. [Seed tests](https://openreview.net/forum?id=B9kUJuWrYC&noteId=xVm8vIIdyW), [ten participants out of fifty](https://openreview.net/forum?id=B9kUJuWrYC&noteId=7bfvEUMQz5) and [the MADA ablation](https://openreview.net/forum?id=B9kUJuWrYC&noteId=mCcdI8qtQj) help. Table 5 reports Dirichlet MNIST FID 70.9146 versus 58.7524 in the reply. [The reviewer refocuses on absolute quality and tuning](https://openreview.net/forum?id=B9kUJuWrYC&noteId=BIcGKFO1QR). The [task explanation](https://openreview.net/forum?id=B9kUJuWrYC&noteId=I7HXgGFqea), [narrowed comparison class](https://openreview.net/forum?id=B9kUJuWrYC&noteId=aXCKx1toEj) and [deployment examples](https://openreview.net/forum?id=B9kUJuWrYC&noteId=eFdPJ1xLf5) lead to [reconsideration](https://openreview.net/forum?id=B9kUJuWrYC&noteId=q0H43E3nnY) and [a score update](https://openreview.net/forum?id=B9kUJuWrYC&noteId=kcfSKN8DjB). The [subsequent learning-rate sweep](https://openreview.net/forum?id=B9kUJuWrYC&noteId=gRFkN9bXvA) brings GS-WGAN to 96.19, still behind 34.20 (Table 14).

[Aeqb](https://openreview.net/forum?id=B9kUJuWrYC&noteId=9NWYlCrFNH) asks how far this sits from centralized training and diffusion. [The reply](https://openreview.net/forum?id=B9kUJuWrYC&noteId=djLLh5zdne) gives centralized MNIST FID 5.82 versus 34.20 under several additional constraints, and a preliminary nonprivate diffusion-loss trial. [Larger tests](https://openreview.net/forum?id=B9kUJuWrYC&noteId=PBmyBOuHk1) also omit privacy. [1FdJ](https://openreview.net/forum?id=B9kUJuWrYC&noteId=jNPLNf4UsO) requests scale and computational costs. [CelebA at 128 pixels](https://openreview.net/forum?id=B9kUJuWrYC&noteId=HjtdezziLu) has recall .006. The [operation comparison](https://openreview.net/forum?id=B9kUJuWrYC&noteId=jIOqhImbMx) places PRISM between two baselines without isolating masking overhead (Tables 8–9).

## What acceptance settles

The [chair](https://openreview.net/forum?id=B9kUJuWrYC&noteId=iKjfSkfigb) reports no opposition to acceptance. The new component earns empirical credit. Appendix A gives a nominal budget of (9.8, 10⁻⁵), but Algorithm 1 still appears to sample from the original probability after adding noise to a separate variable. Confirm the implemented mechanism and accountant inputs independently before treating the stated budget as verified.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [NWco](https://openreview.net/forum?id=B9kUJuWrYC&noteId=46XKECH6dr) | 80 | substantive | Distinguishes generic improvement from reducing the penalty of heterogeneity and returns to the unexpected CelebA result. Does not isolate the effect experimentally. |
| [EU7U](https://openreview.net/forum?id=B9kUJuWrYC&noteId=MsCKJbPMQ1) | 80 | substantive | Separates practical quality from centralized parity, requests partial participation and pursues baseline tuning over several exchanges. Updates before the final sweep. |
| [Aeqb](https://openreview.net/forum?id=B9kUJuWrYC&noteId=9NWYlCrFNH) | 60 | mixed | Requests centralized and diffusion comparisons to interpret older benchmarks. Does not separate privacy from decentralization costs. |
| [1FdJ](https://openreview.net/forum?id=B9kUJuWrYC&noteId=jNPLNf4UsO) | 50 | mixed | Identifies mask-search cost and scale as separate concerns. Offers no concrete matched comparator or follow-up. |

<!-- checked pages=1-24 reviews=all discussion=all -->
