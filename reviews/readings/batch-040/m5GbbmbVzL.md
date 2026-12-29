# ActionPiece — Rethinking Action Tokenization for Autoregressive Vision-Language-Action Models

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 17 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=m5GbbmbVzL#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=m5GbbmbVzL) · [Chair](https://openreview.net/forum?id=m5GbbmbVzL&noteId=VLm77P4PEX) · [Reject](https://openreview.net/forum?id=m5GbbmbVzL&noteId=DvOiBRvaWs)

## What survives compression of two nearby motions?

The pointwise error on a demonstration can be small enough to look excellent and large enough to reverse a small correction between demonstrations. ActionPiece measures the Spearman correlation of physical distances from each anchor to its original 32 nearest neighbors before and after reconstruction. Physical Rank Consistency (PRC) incorporates translation, rotation and gripper differences (pp. 3–5). A uniform contraction could preserve every rank while attenuating every correction. New neighbors can also enter the top 32 without changing PRC.

Training compares one near and one far chunk per anchor at batch percentiles 5 and 95. PRP encourages the right ordering in encoder and quantized features. QR does so for divergences between code assignment distributions (pp. 5–6). A frozen tokenizer emits 16 symbols per eight steps from one 512-entry quantizer. Under matched policy training, success reaches 94.8% on LIBERO and 68.8% on LIBERO-Plus, gains of 1.1 and 4.5 points over each benchmark’s strongest comparator (Table 1, p. 7).

## The replies that bypass the trained policy

[66PF](https://openreview.net/forum?id=m5GbbmbVzL&noteId=8wSxp7GDBz) asks whether small corrections actually survive. [Among 14,638 same-task pairs from different episodes](https://openreview.net/forum?id=m5GbbmbVzL&noteId=d36JSo990e), median relative translation-difference error falls from 0.299 to 0.137 versus plain VQ and all six component reversal rates decline. [Overlap](https://openreview.net/forum?id=m5GbbmbVzL&noteId=NHzs3JOld0) rises from 90.50% to 94.87%. [Three LIBERO runs](https://openreview.net/forum?id=m5GbbmbVzL&noteId=q8pAbahLHP) separate ActionPiece from ActionCodec, 94.77% versus 93.62% on average. The authors deny tuning on external evaluations. Jointly matching utilization and reconstruction remains open. [66PF raises the recommendation with low confidence](https://openreview.net/forum?id=m5GbbmbVzL&noteId=fxbDZwdtFo).

[aGF5](https://openreview.net/forum?id=m5GbbmbVzL&noteId=Hx1AOE9i95) notices the Neighborhood loss improves policy success despite worsening both reconstruction and PRC (Table 6, p. 17). [The authors](https://openreview.net/forum?id=m5GbbmbVzL&noteId=muDKoMe4Nf) suggest some actions are interchangeable and extend the comparison to two backbones. They [explain the separate losses](https://openreview.net/forum?id=m5GbbmbVzL&noteId=u0ll3sCEzY) and [replay the very same demonstrations](https://openreview.net/forum?id=m5GbbmbVzL&noteId=2Sew6gwVz6). Without any policy prediction, successful handovers rise from 12 to 19 of 20 and insertions from 14 to 20 versus plain VQ. This locates a real failure at the codec. It leaves the reason for the improvement open. No reassessment follows the [revision notice](https://openreview.net/forum?id=m5GbbmbVzL&noteId=OveENUZgJn).

## When the ostensibly cleaner control changes the problem

[T2rp](https://openreview.net/forum?id=m5GbbmbVzL&noteId=bWG0uXFpWz) challenges the link between coarse training and local evaluation. [Generic SIGReg](https://openreview.net/forum?id=m5GbbmbVzL&noteId=ATIJVDhzzG) already gives PRC 0.950 versus 0.953. The [joint-control and local-pair experiments](https://openreview.net/forum?id=m5GbbmbVzL&noteId=Zcca2CViDg) and [depth comparison at fixed token count](https://openreview.net/forum?id=m5GbbmbVzL&noteId=x9qYGEY05g) answer portability and budget concerns. [T2rp](https://openreview.net/forum?id=m5GbbmbVzL&noteId=b76G1mCyuH) rejects deliberately conflicting labels as a clean control. [Keeping QR fixed](https://openreview.net/forum?id=m5GbbmbVzL&noteId=EPOEN3K57R), swapping SIGReg for PRP gives 67.4% versus 68.8% on Plus. Combining all three gives 69.4%.

[Sampling more misordered pairs](https://openreview.net/forum?id=m5GbbmbVzL&noteId=5zdpxJ4pNh) fails to explain why purely local pairs fare worse. [Pressed again](https://openreview.net/forum?id=m5GbbmbVzL&noteId=LQahqICSeG), the authors [identify a trade-off](https://openreview.net/forum?id=m5GbbmbVzL&noteId=EZ8gjW68gS). Even at zero margin and equal distances, the softplus derivative is −0.5. Enlarging tiny gaps can raise PRC while worsening reconstruction. [T2rp raises to 3](https://openreview.net/forum?id=m5GbbmbVzL&noteId=MLocPDFmfJ). The [chair rejects](https://openreview.net/forum?id=m5GbbmbVzL&noteId=VLm77P4PEX) over attribution and single-run ablations. Small numerical PRC differences remain statistically unresolved. A transferable test would vary pressure on nearly tied pairs and repeat the replay with SIGReg at matched reconstruction error.

The [revision summary](https://openreview.net/forum?id=m5GbbmbVzL&noteId=BaRhgcc9eQ) and [confirmation](https://openreview.net/forum?id=m5GbbmbVzL&noteId=71XbY300LE) describe Tables 9–12 beyond the archived PDF. Page 10 discloses author AI assistance with translation, polishing and coding.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [66PF](https://openreview.net/forum?id=m5GbbmbVzL&noteId=8wSxp7GDBz) | 70 | substantive | Connects the distance metric to signed errors in real corrections and separates rollout noise from seed effects. The upgrade offers limited detail. |
| [aGF5](https://openreview.net/forum?id=m5GbbmbVzL&noteId=Hx1AOE9i95) | 60 | substantive | Uses the anomalous Neighborhood row to motivate separating policy failure from reconstruction failure. No response to the replays is archived. |
| [T2rp](https://openreview.net/forum?id=m5GbbmbVzL&noteId=bWG0uXFpWz) | 80 | substantive | Revisits two successive explanations against new measurements, proposes the SIGReg combination and explains which remaining doubts affect the score. |

<!-- checked pages=1-19 reviews=all discussion=all -->
