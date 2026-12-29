# Beyond Regression — Probabilistic Ranking for Financial Forecasting

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 7 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=0F0TtaLoHM#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=0F0TtaLoHM) · [Chair](https://openreview.net/forum?id=0F0TtaLoHM&noteId=yt2EoGiXs9) · [Reject](https://openreview.net/forum?id=0F0TtaLoHM&noteId=V3kQI487KL)

## A better objective can survive the failure of a particular encoding

The paper asks whether predicting conditional means or medians is appropriate for ranking rare events. In its counterexample a random outcome with mean 0.1 can exceed 0.8, while a constant outcome of 0.2 never does. The mean reverses the correct order (Proposition B.3, pp. 17–18). Across ten equity indices the authors tokenize ten historical days into nine patches, excluding the patch containing the following day. Training-only anchors transform next-day returns into two directional vocabularies of 100 states each. Two heads predict state probabilities and the scores sum the five most extreme states per direction (pp. 3–5).

In 2015–2019 the upward score achieves AUROC 0.8131 for 2% events but only 0.0372 Spearman correlation with returns (Table 9, p. 17). These measure different objectives. Theorem B.5 concerns membership in the selected states at the population optimum. A selected set may omit many threshold crossings even when every member crosses the threshold (pp. 18–20).

## Which alternative would change the conclusion?

[HjXt](https://openreview.net/forum?id=0F0TtaLoHM&noteId=EzzYj2F6Bh) notes sparse states, a single horizon and objectives favoring classifiers. The [authors](https://openreview.net/forum?id=0F0TtaLoHM&noteId=dnWJnOfHLF) defend next-day scope and report that simpler binary and three-class heads beat the codebooks on rank correlation in both main periods. [Broadening the selected states](https://openreview.net/forum?id=0F0TtaLoHM&noteId=OfeK7rNPRx) from five to forty leaves tail discrimination similar despite increasing training support from 9–13 cases per direction and period to over 1,300. [HjXt](https://openreview.net/forum?id=0F0TtaLoHM&noteId=6NMVzifjGs) maintains concerns about horizon and history length.

[TF2d](https://openreview.net/forum?id=0F0TtaLoHM&noteId=xeg3ZEEKqy) asks whether separability using outcome information predicts success from history. The [reply](https://openreview.net/forum?id=0F0TtaLoHM&noteId=3ReDl6qxB0) distinguishes target construction from forecasting and reports held-out state membership. With forty states and seed 42, purity reaches at least 99.7% yet coverage ranges from 61% to 92%. These are properties of realized returns assigned to bins, leaving forecast calibration unmeasured. After [classifier comparisons](https://openreview.net/forum?id=0F0TtaLoHM&noteId=HUHQeODhn7), [TF2d](https://openreview.net/forum?id=0F0TtaLoHM&noteId=7bDSLU79D2) maintains the score.

[kVbL](https://openreview.net/forum?id=0F0TtaLoHM&noteId=HwtvraXbKT) proposes continuous distributional heads under the same input tokens, backbone and training protocol. The [authors](https://openreview.net/forum?id=0F0TtaLoHM&noteId=kX1UO1fDZU) restrict interpretation to ranking and report Gaussian and quantile controls. In 2021–2025 directional precision among the highest 1,000 scores per direction reaches 13.57% versus Gaussian’s 13.53%. [kVbL](https://openreview.net/forum?id=0F0TtaLoHM&noteId=Y4Uf46YHG7) notes quantile ranking trades places with the proposed model across periods.

[3kNS](https://openreview.net/forum?id=0F0TtaLoHM&noteId=PjbbMAGmmA) asks about leakage, computational cost, broader inputs and portfolio outcomes. The [authors](https://openreview.net/forum?id=0F0TtaLoHM&noteId=0y2uWAhQbV) explain that the striking collapse at forty states belongs to scoring both directions with one vocabulary. They give parameter counts, [detail chronological safeguards](https://openreview.net/forum?id=0F0TtaLoHM&noteId=FDPM8OOz9S) and decline to infer portfolio outcomes. [3kNS](https://openreview.net/forum?id=0F0TtaLoHM&noteId=IEbAUbMIaF) remains supportive.

## What to retain

The [chair](https://openreview.net/forum?id=0F0TtaLoHM&noteId=yt2EoGiXs9) recommends [rejection](https://openreview.net/forum?id=0F0TtaLoHM&noteId=V3kQI487KL) while accepting the motivation for probabilistic targets. Separate the value of changing the prediction objective from the value of discretizing the output. To test the latter, compare equal-information predictors of the same quantity and predefine where in the ranked list the benefit should matter.

The manuscript discloses AI help with editing, literature exploration and consistency checks on p. 10. The authors’ impression in their [reply to 3kNS](https://openreview.net/forum?id=0F0TtaLoHM&noteId=0y2uWAhQbV) that this review appeared unaided supplies no independent information about the reviewer’s process.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [HjXt](https://openreview.net/forum?id=0F0TtaLoHM&noteId=EzzYj2F6Bh) | 60 | substantive | Connects small training support to unstable ordering and checks simpler classifiers. The follow-up emphasizes horizon scope without testing why it would reverse results. |
| [3kNS](https://openreview.net/forum?id=0F0TtaLoHM&noteId=PjbbMAGmmA) | 60 | mixed | Questions the large AUROC and engages with the input-modality distinction after rebuttal. The collapse cited as a robustness concern occurs in an ablated scorer. |
| [TF2d](https://openreview.net/forum?id=0F0TtaLoHM&noteId=xeg3ZEEKqy) | 70 | substantive | Distinguishes label separability from historical predictability and asks for held-out coverage across fits. The follow-up does not analyze the remaining five-state coverage gap. |
| [kVbL](https://openreview.net/forum?id=0F0TtaLoHM&noteId=HwtvraXbKT) | 70 | substantive | Specifies a matched distributional control and compares the resulting quantile correlations across periods. Requested threshold calibration concerns a different event from the state posterior. |

<!-- checked pages=1-20 reviews=all discussion=all -->
