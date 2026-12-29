# Codebook-Anchored Prediction Across Physiological Views

Coverage | Paper: pp. 1–12 of 12 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=JONRG94evC#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=JONRG94evC) · [Chair](https://openreview.net/forum?id=JONRG94evC&noteId=AHv5UBeBzL) · [Reject](https://openreview.net/forum?id=JONRG94evC&noteId=smcr9vZUHo)

## Follow the gradient before accepting a freezing ablation

PhysioAnchor learns a shared four-level residual vector quantizer for physiological waveforms. Each sensor retains its own encoder and decoder. A second stage predicts a continuous target representation from another sensor or a lower sampling rate. In the PPG-to-ECG experiment a Transformer receives a prompt derived from five subject characteristics. At inference a predicted feature is projected onto a sum of codewords before waveform decoding (pp. 2–4, Equations 1–6). The cross-rate predictor is trained separately.

The authors split 198 subjects before constructing windows, leaving 40 for testing. Against UA-P2E, subject-averaged RMSE falls from 0.526 to 0.493 and peak F1 rises from 0.704 to 0.739 (Table 1, p. 5). The projection comparison in Table 3 (p. 7) happens to give the same pair of F1 values with a different reference, direct decoding from the same predictor checkpoint. Keep the abstract’s pooled-window values of 0.792 and 0.827 separate. Table 4 (p. 11) reports the projected result and removal of static context, without a matching direct-decoding row.

## What intervention actually took place?

[ZGe4](https://openreview.net/forum?id=JONRG94evC&noteId=Z5hhdY4Au4) checks the computation graph. Table 3 suggests that unfreezing the last quantizer raises RMSE to 0.506 and also unfreezing the decoder raises it to 0.524. Equation 6 minimizes error to a stopped encoder target. Neither the decoder nor the quantizer sits on the stated loss path. Merely enabling gradients on their parameters cannot produce these adaptations. An extra reconstruction loss or moving-average update might explain them. The control would need the same objective and a record of which parameters actually changed. This is an unresolved description gap.

The same reviewer points out that the decoder was trained to consume quantized latents. Direct decoding at inference changes its input distribution. [eQBx](https://openreview.net/forum?id=JONRG94evC&noteId=o6oBQg0b4i) also asks to train a continuous autoencoder from the start, then compare complete prediction systems alongside separate modality-specific codebooks. Table 6 (p. 12) instead compares two discrete ECG autoencoders at equal stored codebook size. Their nominal fixed-length indices cost 12 versus 40 bits per position. That result cannot establish the benefit of sharing. eQBx also requests an independent paired dataset with matched conditioning.

[tDtS](https://openreview.net/forum?id=JONRG94evC&noteId=LZNPBCIOiZ) asks how high-rate targets are constructed given the 100 Hz preprocessing on p. 4. Table 2 (p. 6) reports 250 and 500 Hz results without clarifying the reference signal path. The masked operator, downstream utility and robustness to retraining remain underdescribed. Subject dispersion from one run cannot quantify training instability (Appendix B, p. 10).

## Read the decision within the available record

The [chair](https://openreview.net/forum?id=JONRG94evC&noteId=AHv5UBeBzL) cites additional experiments and modest sharing benefits before [rejection](https://openreview.net/forum?id=JONRG94evC&noteId=smcr9vZUHo). Both archived note sources contain no replies, and pp. 7–8 explicitly leave sharing untested. The extra results cannot be checked here. Preserve the same-checkpoint projection finding and the authors’ caution about plausible but individually inaccurate reconstructions. Authors disclose Codex assistance with presentation and language (p. 9).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [ZGe4](https://openreview.net/forum?id=JONRG94evC&noteId=Z5hhdY4Au4) | 70 | substantive | Traces the gradient path to show why an adaptation claim needs an unstated update and proposes two distinct controls. No implementation evidence resolves it. |
| [tDtS](https://openreview.net/forum?id=JONRG94evC&noteId=LZNPBCIOiZ) | 60 | mixed | Identifies missing high-rate reference construction and cross-rate architecture detail. The downstream request leaves the endpoint unspecified. |
| [eQBx](https://openreview.net/forum?id=JONRG94evC&noteId=o6oBQg0b4i) | 60 | substantive | Proposes matching conditioning across an external cohort and training the continuous baseline through both stages. Offers little diagnosis of the existing projection result. |

<!-- checked pages=1-12 reviews=all discussion=all -->
