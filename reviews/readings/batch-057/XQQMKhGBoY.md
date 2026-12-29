# Accelerate Quantization Aware Training for Diffusion Models with Difficulty-aware Time Allocation

Coverage | Paper: pp. 1–15 of 15 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 8 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=XQQMKhGBoY#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=XQQMKhGBoY) · [Chair](https://openreview.net/forum?id=XQQMKhGBoY&noteId=rTfGZuAMgj) · [Reject](https://openreview.net/forum?id=XQQMKhGBoY&noteId=xkM20PedHh)

## Where does the saved training time come from?

DFastQ accelerates quantization-aware adaptation of an existing diffusion model. The baseline distills full-precision noise estimates into a quantized network, using EfficientDM without LoRA. DFastQ predicts probabilities of dropping examples at each denoising timestep. A penalty targets their sum and a second makes it costly to drop steps with highly variable recent loss (Eqs. 5–11). The losses are optimized jointly by the predictor. A high coefficient of variation could arise from rapid improvement, irreducible noise or a very small mean. None guarantees a high return from the next update.

[ZPir](https://openreview.net/forum?id=XQQMKhGBoY&noteId=xhiyc65dYH) asks how difficulty is tracked, how it compares to uniform effort and what bit width changes. The [authors specify](https://openreview.net/forum?id=XQQMKhGBoY&noteId=bcomHgppZ3) five recent observations updated after backpropagation. Figure 5 tests uniform and fixed linear dropping. Appendix A.2 demonstrates that allocation follows the proxy, leaving open whether the proxy estimates marginal benefit. The direction in §3.2 is internally inconsistent. The appendix identifies timestep 1 as difficult and 981 as easy.

[j5gh](https://openreview.net/forum?id=XQQMKhGBoY&noteId=ITaNskTPU9) asks whether the predictor can do worse than uniform and how stable the settings are. The [answer](https://openreview.net/forum?id=XQQMKhGBoY&noteId=UscdqFMI3K) and [requested revisions](https://openreview.net/forum?id=XQQMKhGBoY&noteId=gU7aDQACcf) clarify that uniform dropping is a control. There is no fallback guarantee. Table 3 varies the drop budget on one setting. A useful control would replay the learned average allocation throughout a fresh run to isolate whether online changes matter.

## Keep the strongest part of a flawed objection

[vQPX](https://openreview.net/forum?id=XQQMKhGBoY&noteId=c7XYm6atqY) worries that a target sum of 0.6 times the number of timesteps makes probabilities invalid. It permits a mean of 0.6. A soft penalty alone does not enforce individual bounds, but [the authors report clipping](https://openreview.net/forum?id=XQQMKhGBoY&noteId=ODt0Ry0tVO). The [subsequent demand for training from scratch](https://openreview.net/forum?id=XQQMKhGBoY&noteId=89Q8IwdNdR) changes the [checkpoint adaptation task](https://openreview.net/forum?id=XQQMKhGBoY&noteId=CRi2ACedSk).

The same reviewer spots a more consequential issue. Section 4.1 specifies evaluation every 100 iterations and selection after two successive deteriorations. Section 4.2 selects iteration 350 on SD-1.4 W4A8 because it already beats the baseline. Figure 5 reports an even better eventual score. A timed comparison should predeclare the same quality threshold and evaluation cadence, distinguish the selected checkpoint from the cost of discovering it, and count full-precision data generation (Appendix A.5). The paper selects on the test set. Separate validation would permit an independent quality check.

[z9WH](https://openreview.net/forum?id=XQQMKhGBoY&noteId=6RGFLae1ZL) contests novelty, asks why extra updates beat learning-rate tuning and cites several sampling speedups that address inference. The [relevant comparison](https://openreview.net/forum?id=XQQMKhGBoY&noteId=NvNDCCUKhL) adapts asymmetric sampling to QAT and finds it worse. The [remaining disagreement](https://openreview.net/forum?id=XQQMKhGBoY&noteId=SBnVoJZ6rQ) concerns effect size and attribution. The [second reply](https://openreview.net/forum?id=XQQMKhGBoY&noteId=YNCekFHTb8) argues tuning is costly, leaving its effect unmeasured. [The score stands](https://openreview.net/forum?id=XQQMKhGBoY&noteId=cMZLytmeGV). Table 1’s roughly 24–30% savings concern Stable Diffusion. DiT saves 18% (Table A1) and EDM 16% in the reply, both with slightly worse FID. The [chair](https://openreview.net/forum?id=XQQMKhGBoY&noteId=rTfGZuAMgj) reports a split rejection. Preserve the evidence for potentially faster fine-tuning alongside the unresolved stopping rule.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [ZPir](https://openreview.net/forum?id=XQQMKhGBoY&noteId=xhiyc65dYH) | 50 | mixed | Asks about the update window and bit-width tradeoffs but partly repeats ablations already present. |
| [j5gh](https://openreview.net/forum?id=XQQMKhGBoY&noteId=ITaNskTPU9) | 60 | substantive | Identifies the difference between an ablation and a fallback. The follow-up asks for visibility without settling the failure case. |
| [vQPX](https://openreview.net/forum?id=XQQMKhGBoY&noteId=c7XYm6atqY) | 60 | mixed | Raises a checkable early-stopping confound, but the probability concern conflates a sum and an individual constraint. Training from scratch changes the task. |
| [z9WH](https://openreview.net/forum?id=XQQMKhGBoY&noteId=6RGFLae1ZL) | 60 | mixed | Elicits an additional sampler and model comparison and returns to the smaller effect. Several cited accelerators target inference and the proposed learning-rate gain lacks evidence. |

<!-- checked pages=1-15 reviews=all discussion=all -->
