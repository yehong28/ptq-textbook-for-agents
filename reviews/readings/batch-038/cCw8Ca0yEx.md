# LaFree World Model — Label-Free Pretraining for Action-Conditioned JEPA World Models

Coverage | Paper: pp. 1–19, all extracted text including references, through Appendix F. Rebuttal table renumbering is outside this extraction | Reviews: 3/3 | Discussion: 14/14 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · cCw8Ca0yEx](https://openreview.net/pdf?id=cCw8Ca0yEx) · [Reject](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=AT0pNfCiKI)

## The point of a bottleneck that disappears

In [Figure 1 and Eq. 3](https://openreview.net/pdf?id=cCw8Ca0yEx#page=4), a code inferred from consecutive frames can leak the very future the model must predict. Limiting that channel to log₂ K bits does not determine what those bits encode. During [grounding](https://openreview.net/pdf?id=cCw8Ca0yEx#page=14) the authors remove the inverse model and codebook, replace them with raw actions and update the encoder and predictor on labeled data. The question is whether this pretraining leaves a useful planner. It is a quality comparison, with no runtime compression from the codebook. [Table 6](https://openreview.net/pdf?id=cCw8Ca0yEx#page=16) uses different precisions and caching policies across native planners.

At the 15-step goal offset, with up to 30 executed actions, [Table 1](https://openreview.net/pdf?id=cCw8Ca0yEx#page=7) shows gains over LeWM at both label budgets on four simulated tasks. LeWM sees fewer observations. The frozen-encoder continuous competitor sees unlabeled trajectories too and wins on TwoRoom in this version. [Table 2](https://openreview.net/pdf?id=cCw8Ca0yEx#page=8) contains the more surprising result. On PushT, removing quantization lowers latent prediction MSE about sixtyfold while planning success drops to 18%. Compare to 59.3% at K = 64 or 60.7% at K = 16. The paper's three evaluation seeds are distinct from its [more limited pretraining-seed experiment](https://openreview.net/pdf?id=cCw8Ca0yEx#page=16).

## A dialogue about what to remove

[4oDv](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=3BNbp540l8) challenges whether goals are held out, the horizon meaningful, the baseline competitive and each added loss justified. The [reply](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=dfybX5TQ0Z) rules out training goals and differentiates the main predictor, a separate decoder with a detached target and a code-only direction loss. The [initial follow-up](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=gABd5XdlRR) keeps the objection. After the [revision](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=QkxyYBUubT), the [reviewer specifies a simpler architecture](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=NoabwhCavf) with only the inverse model added. The [authors map the paths](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=P2OqYl8dOM) in [Fig. 2](https://openreview.net/pdf?id=cCw8Ca0yEx#page=6) back to Table 2. Removing decoder supervision gives 26.7%, blocking the main prediction gradient to the inverse model gives 56%, using both gives 59.3%. That is substantial evidence for the decoder signal on PushT. The first comparison still includes the direction loss.

The [next objection](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=yoTihdNfkW) is sharper. If a stable target matters, could a detached or moving-average target for the main predictor suffice? Do sampled Cube goals even require moving the cube? The [authors](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=KJ39v4TUhU) concede the alternative is untested and many goals require only arm movement. [Assessment unchanged](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=NBqo3kQhRj), [authors acknowledge](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=kTxOQ1lrQs). Measuring displacement and required contact would say more about difficulty than counting frames.

[3Suc](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=2gi1NX5wYk) asks what exceeds Genie or Garrido, whether general pretraining suffices and whether two independently learned spaces permit an MSE comparison. The [new controls](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=dI3Fh4NJNR) give constant-action pretraining 26.7% on PushT but already 80% on Cube against 82% for the full model. Removing direction shaping costs only 0.2–2.6 points across environments. Shuffling actions decreases within-space R² from 0.9999 to −0.38 without VQ versus 0.992 to 0.984 with VQ. This supports much greater dependence on the continuous channel. It cannot by itself identify what was copied. Following [revision](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=3iIUExfyRS), [novelty remains disputed](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=nJ4PwNUAyR).

[ezKs](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=9KiuEBkvz5) asks about two versus ten epochs, tuning parity and LAPO. The [reply](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=Eh0ZQbDm5H) matches labeled training, distinguishes pretraining cost, tests a LAPO-derived inverse model and reports fixed K = 16. Retuning the variance regularizer changes TwoRoom at 10% from 83.3 vs 78.0 to 99.3 vs 85.3. The [revision notice](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=s8SHg8WICe) describes new tables absent from this version.

## Correction for the textbook

The [chair](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=apklx55Wi3) credits the prediction reversal but doubts incremental value. Separate the strong single-task decoder result from smaller effects elsewhere. [Table 7](https://openreview.net/pdf?id=cCw8Ca0yEx#page=17) gives nearly equal effective vocabularies with and without decoder supervision, 61.53 and 61.24. Utilization demonstrably fails to select the better planner. Also [§5.3](https://openreview.net/pdf?id=cCw8Ca0yEx#page=9) reverses the sign of the substitution test. [Appendix E](https://openreview.net/pdf?id=cCw8Ca0yEx#page=18) reports **increased** error in 465/512 windows, consistent with [Table 9](https://openreview.net/pdf?id=cCw8Ca0yEx#page=19). Always retain an identity substitution and a downstream endpoint.

[Author disclosure](https://openreview.net/pdf?id=cCw8Ca0yEx#page=10) covers AI help with literature, writing, formatting, brainstorming, methodological feedback and GPU infrastructure.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 4oDv](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=3BNbp540l8) | 80 | substantive | Reads the revised ablation, specifies the missing simpler system, then derives a replacement control from the explanation and questions actual task displacement. Initial training-set suspicion was corrected. |
| [Reviewer 3Suc](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=2gi1NX5wYk) | 70 | substantive | Detects the independent-space MSE problem and requests a data-matched comparator after noticing the interface disappears. The final novelty judgment does not weigh individual results. |
| [Reviewer ezKs](https://openreview.net/forum?id=cCw8Ca0yEx&noteId=9KiuEBkvz5) | 60 | mixed | Cross-checks epoch counts and task-specific tuning and links a missing related approach. Its policy training objective complicates direct comparison. |

<!-- checked pages=1-19 reviews=all discussion=all -->
