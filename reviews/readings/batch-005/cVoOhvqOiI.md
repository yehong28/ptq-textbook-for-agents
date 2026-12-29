# Where Low Precision Bends Gradients

Coverage | Paper: pp. 1–85 of 85 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 15 author replies, both reviewer follow-ups, chair report and decision. The archived paper ends at Appendix G. New Appendix H results are taken from replies.

[Manuscript](https://openreview.net/pdf?id=cVoOhvqOiI#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=cVoOhvqOiI) · [Chair](https://openreview.net/forum?id=cVoOhvqOiI&noteId=TCSSsCqSf9) · [Reject](https://openreview.net/forum?id=cVoOhvqOiI&noteId=njPbWH4YdL)

## A strong mechanism with several equally good rulers

Which parts of low-precision training deserve higher precision? Figure 2 (p. 5) makes a crisp case against ranking by local reconstruction error. Quantizing the GPT-2 logits or final LayerNorm output creates roughly 3% local error in either case. Their relative parameter-gradient shifts are about 62% and 3%. These shifts measure vector differences. The proposed allocation score measures **rotation**, using one minus cosine similarity to the reference gradient or to an AdamW update computed at identical optimizer state. A greedy search scores the whole candidate mask by improvement per unit cost (§§4–5, pp. 5–7).

The cleanest experiment mixes the reference direction with the quantized gradient length, then reverses the swap. With clipping disabled, tuned learning rates and quantizers off at evaluation, three-seed AdamW loss goes from 3.248 for BF16 to 3.249 with the length change alone and 3.645 with the direction change alone. Momentum SGD gives the same ordering of damage (Table 15, p. 61). This control matters because clipping already normalizes every gradient in the main continued-pretraining trials (pp. 57, 78). The local step-size argument on pp. 25–26 cannot predict a whole trajectory by itself.

## What does the score uniquely buy?

[PHqz](https://openreview.net/forum?id=cVoOhvqOiI&noteId=re8G5CGL2D) asked for a score swap with the search held fixed, plus reselection during training. The [matched search](https://openreview.net/forum?id=cVoOhvqOiI&noteId=unFrHMmjyS) changes which passes receive precision. At 355M, all twelve chosen actions protect forward computation, versus one under reconstruction. But the [eight-way comparison](https://openreview.net/forum?id=cVoOhvqOiI&noteId=0js6h5NzZW) shows full-update L2 and update rotation select identical masks at both 124M budgets. The [two-by-two ablation](https://openreview.net/forum?id=cVoOhvqOiI&noteId=mUS1zeEXPr) strengthens the case for following the error through AdamW. Both metrics improve when moved from gradients to updates at 355M and 774M. They tie at 355M, and update L2 wins narrowly at 774M. [PHqz maintained the rating](https://openreview.net/forum?id=cVoOhvqOiI&noteId=fMFUp8zqGu). The [final explanation](https://openreview.net/forum?id=cVoOhvqOiI&noteId=wqzk9KINjR) makes the agreement informative. With nearly equal lengths, squared relative L2 nearly equals twice the cosine distance.

[Reselection at four checkpoints](https://openreview.net/forum?id=cVoOhvqOiI&noteId=YQlMo4oTk2) barely changes direction repair during 124M continued pretraining. Switching once at step 512 of a [separate from-scratch run](https://openreview.net/forum?id=cVoOhvqOiI&noteId=D5EhbJ9nY2) improves policy test loss by 0.00262 across three paired seeds. The two protocols differ in budget and duration too.

[rykv](https://openreview.net/forum?id=cVoOhvqOiI&noteId=LRTZJtqTxy) requested a trained comparison because activation-Fisher ranks the 17 boundary masks slightly better than gradient rotation, 0.98 versus 0.95 (Table 11, p. 57). [At equal boundary cost](https://openreview.net/forum?id=cVoOhvqOiI&noteId=0o7RgosRjH), Fisher still edges out rotation under training arithmetic. Replaying both sets of weights in BF16 favors rotation by 0.00175. [The two evaluations](https://openreview.net/forum?id=cVoOhvqOiI&noteId=JO8jiwNbfp) answer different questions about the deployed policy and learned weights.

## Can the user afford to make this choice?

[kYY2](https://openreview.net/forum?id=cVoOhvqOiI&noteId=XFG5fxFEjQ) challenged action granularity, scale, hardware evidence and dependence on protecting the LM head. Head protection alone closes 99.79% of the FP8 boundary gap (Table 7, p. 52). With that head already protected, simulated NVFP4 block GEMMs offer a separate result. At 16.7% protected work, selecting individual passes closes 51.7% versus at most 19.8% for the tested block rules (Table 28, p. 79). Those validation losses include calibration blocks (p. 78). On [disjoint data at 355M](https://openreview.net/forum?id=cVoOhvqOiI&noteId=l7PjjMf60t), matching the search and work yields a 0.00128 policy-loss gain over conditional Fisher. [Independent selection at GPT-2 XL](https://openreview.net/forum?id=cVoOhvqOiI&noteId=7LMvbtzrig) beats static Fisher at 5.56% work and [loses at 16.67%](https://openreview.net/forum?id=cVoOhvqOiI&noteId=SMNNl4wFiL).

The [single-A100 replay](https://openreview.net/forum?id=cVoOhvqOiI&noteId=OsodCBwlVu) costs 2,592 seconds for full calibration versus Fisher’s 277. A [two-stage search](https://openreview.net/forum?id=cVoOhvqOiI&noteId=OAWWCnxSSR) halves calibration on eight A100s. [kYY2 remained unconvinced](https://openreview.net/forum?id=cVoOhvqOiI&noteId=LgphbSmF7o). The [authors’ amortization argument](https://openreview.net/forum?id=cVoOhvqOiI&noteId=PnAXJm2KHg) and [native FP8 evidence for rykv](https://openreview.net/forum?id=cVoOhvqOiI&noteId=RcpRznxAck) use four coarse Llama policies, with 4.6% less total time than BF16. Native FP4 measurements exclude quantization and non-GEMM work (Table 27, p. 76).

The [chair](https://openreview.net/forum?id=cVoOhvqOiI&noteId=TCSSsCqSf9) valued the mechanism and recommended rejection over marginal selector gains and missing complete FP4 timing. The transferable experiment compares the cost and quality of decisions **where the candidate scores disagree**. A direction-sensitive failure can be real even when a familiar metric detects it equally well.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [PHqz](https://openreview.net/forum?id=cVoOhvqOiI&noteId=re8G5CGL2D) | 70 | substantive | Holds search fixed to replace the score and revisits whether bending adds value over full-update distance. |
| [kYY2](https://openreview.net/forum?id=cVoOhvqOiI&noteId=XFG5fxFEjQ) | 70 | substantive | Presses on how much protection of a single component explains and whether the remainder pays for calibration. |
| [rykv](https://openreview.net/forum?id=cVoOhvqOiI&noteId=LRTZJtqTxy) | 70 | substantive | Uses the stronger Fisher ranking over boundary masks to ask for a trained comparison. This directly tests the rationale. |

<!-- checked pages=1-85 reviews=all discussion=all -->
