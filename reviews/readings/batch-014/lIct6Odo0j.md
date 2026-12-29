# Budgets Transfer, Hardness Labels Do Not — Auditing What Survives Quantization of Reasoning Models

Coverage | Paper: pp. 1–21, all extracted text including references and appendices | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · lIct6Odo0j](https://openreview.net/pdf?id=lIct6Odo0j) · [Reject](https://openreview.net/forum?id=lIct6Odo0j&noteId=5V260Flel3)

## What can a full-precision measurement buy?

The authors ask whether a serving team can reuse the token limit or training team can reuse prompt difficulty labels after quantization. The two decisions have different failure costs. [§3 and Algorithm 1](https://openreview.net/pdf?id=lIct6Odo0j#page=12) evaluate 8k, 16k and 32k token caps with paired decoding streams. They select by all-item accuracy only if long-budget truncation is below 5%. Separately, they score eight traces per prompt at 16k and label at most two correct as hard. Training candidates must also have a correct BF16 teacher trace of at least 512 tokens.

On Qwen3.5-4B with GPTQ-W4, [Table 1](https://openreview.net/pdf?id=lIct6Odo0j#page=5) gives a mean loss of 0.59 percentage points from inheriting the BF16 cap on GPQA, with a signed interval of −1.94 to +0.76. Only one seed incurs a loss. [Table 2](https://openreview.net/pdf?id=lIct6Odo0j#page=6) gives a different answer for labels. Of 605 W4-hard items, 276 also qualify under BF16. Jaccard overlap is 0.414 versus 0.593 for BF16 repeats and 0.652 for W4 repeats. Matching set sizes still gives only 0.383. Among 1,746 prompts completed in all arms the cross-precision overlap remains low at 0.537, while W4 mid versus long recovers to 0.639, close to repeat agreement.

## Check the denominators first

[b6dN](https://openreview.net/forum?id=lIct6Odo0j&noteId=wg3YT4CNXu) praised the noise controls and candid negative results but flagged dense presentation and an unexplained GPQA discrepancy. [Table 13](https://openreview.net/pdf?id=lIct6Odo0j#page=17) reports 76.26% for BF16 at **mid**, the **long** value in [Table 6](https://openreview.net/pdf?id=lIct6Odo0j#page=13), where mid is 72.22%. A further internal check matters. [§3.1](https://openreview.net/pdf?id=lIct6Odo0j#page=4) counts truncated traces as wrong. Then the number correct cannot exceed the number finished. Yet seed 42 has 140 correct versus 119 finished at the BF16 short cap, and 121 versus 109 at W4. For BF16, 87.39% of 119 gives about 104 finished successes. Reconcile these counts against per-item logs before relying on the estimated budget cost.

The same reviewer identified the change from 0.83 overlap on unrestricted OpenR1 to 0.414 after teacher filtering [in §A.10](https://openreview.net/pdf?id=lIct6Odo0j#page=16). Common failures outside the trainable set could inflate agreement. The source leaves this decomposition open. [§A.17](https://openreview.net/pdf?id=lIct6Odo0j#page=20) uses short MMLU-Redux calibration examples. Long reasoning calibration and exact overlap checks against MMLU-Pro would test recipe dependence.

## What remains after the statistical controls

[ZBP6](https://openreview.net/forum?id=lIct6Odo0j&noteId=dOLVSJBmDM) questioned whether an optimum at the longest tested cap establishes transfer. Finishing more answers can itself be valuable. The gate does not test an interior optimum or model serving costs. Extend the grid, price actual tokens, and check held-out performance, including other settings such as temperature. For hardness, [§5.4 and Table 5](https://openreview.net/pdf?id=lIct6Odo0j#page=8) simulate traces after a global shift and rescaling of latent logits. Predicted overlap of 0.523 exceeds 0.414. The reviewer wanted estimation details and the decision test itself, agreement of corrected labels with actual W4 labels on fresh prompts relative to a W4 rerun.

[pKGw](https://openreview.net/forum?id=lIct6Odo0j&noteId=UkoNVGsT8I) suggested more flexible monotone recalibration and retraining on corrected labels. [§A.10](https://openreview.net/pdf?id=lIct6Odo0j#page=16) documents hundreds of grading fixes while the trained models retain earlier selections. The apparent 6.7-item GPQA win for long-hard oversampling over the full pool becomes a 1.3-item deficit against a random 355-prompt pool with equal repetition [in Table 3](https://openreview.net/pdf?id=lIct6Odo0j#page=6). [Paired intervals](https://openreview.net/pdf?id=lIct6Odo0j#page=15) all cross zero. Thus label instability alone gives little economic reason to pay for relabeling.

The [chair](https://openreview.net/forum?id=lIct6Odo0j&noteId=AMIAExt9VD) emphasized narrow replication. RTN has at least one truncation for 92% of its hard set and a poorly calibrated repeat simulation on the [restricted subset](https://openreview.net/pdf?id=lIct6Odo0j#page=19). No author reply is archived. Retain the repeated-measurement and equal-repetition controls. Treat optimal budget transfer, irreparability of old labels and value of remeasurement as three open decisions.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [b6dN](https://openreview.net/forum?id=lIct6Odo0j&noteId=wg3YT4CNXu) | 60 | substantive | Finds a specific GPQA inconsistency amid broader presentation comments. The configurations still need matching. |
| [ZBP6](https://openreview.net/forum?id=lIct6Odo0j&noteId=dOLVSJBmDM) | 70 | substantive | Points out that an endpoint optimum can follow from completing more answers even if the hardness predictor fails. |
| [pKGw](https://openreview.net/forum?id=lIct6Odo0j&noteId=UkoNVGsT8I) | 70 | substantive | Follows corrected labels into model selection and separates remapping predictions from retraining. |

<!-- checked pages=1-21 reviews=all discussion=all -->
