# A Tilted Bowl Is Not a Slippery Slope: Compressing Looped Models
Coverage | Paper: archived extracted text pp. 1–31 of 31 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 4 author responses, 2 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=zaBYeZd24c) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=zaBYeZd24c&noteId=tZ8HKk4cI3)

## Three different claims about a repeated weight error

Does using rounded weights repeatedly force an ever-widening accuracy gap? Can an accurate loop rescue a bad state? Should a device actually store both versions? The reviews make this paper unusually valuable because those questions have different answers.

[Sections 2–3, pp. 3–5](https://openreview.net/pdf?id=zaBYeZd24c#page=3) compare the same examples at the same depth to each model's own full-precision run across 33 models, 24 of them puzzle solvers. Rounding changes a repeated map. At a full-precision settled state, one application of the new map creates a relative displacement the authors call the push. A contraction with factor L below one bounds eventual displacement by push divided by 1−L. The observed median ratio of the last three step lengths along one trajectory cannot certify contraction in every direction. The perturbation can also grow transiently before saturating.

[Tables 7–11, pp. 17–18](https://openreview.net/pdf?id=zaBYeZd24c#page=17) give the narrow result. Among 22 surviving A100 puzzle configurations, no endpoint gap widens significantly along outer cycles, one widens along supervision steps and three widen along fast inner cycles. Conditioning on survival at default depth matters. DEQ-Transformer w4t reaches residual 0.000052 versus 0.025 in FP32 while perplexity is 2,395 versus 23.14. A solver can converge beautifully to a useless answer. The DDIM counterexample measures FID to full-precision samples as the sampling schedule changes, a different experiment from iterating one autonomous map.

[Tables 12–16, pp. 19–20](https://openreview.net/pdf?id=zaBYeZd24c#page=19) show that fresh zero-mean noise can collapse a model. Introducing a consistent sign is unnecessary. This leaves variance accumulation and nonlinear bias possible. The main long-run fixed/fresh comparison also changes injection site from weights to activations. The claim that attention sharpens to one position and thereby repairs some fixed errors failed its own test.

## What was predicted, and with what information?

- [Tables 17–19, pp. 21–23](https://openreview.net/pdf?id=zaBYeZd24c#page=21) record failed predictions. A majority of collapsed models still have shrinking steps. Returning to the full-precision answer under full-precision continuation is a poor collapse classifier. Four finishing steps often fall short. Median retained accuracy reaches 96% after sixteen full-precision steps and 95% after sixteen 8-bit steps. The 0.997 gain correlation uses twenty matched models, baseline correctness indicators and a sixteen-step return test to predict eight-step gains. It is a diagnostic with substantial information about the intervention.
- [Appendix F, pp. 23–26](https://openreview.net/pdf?id=zaBYeZd24c#page=24) estimates sensitivity from one noisy step on 256 unlabeled inputs. The tolerance coefficient called room is fitted from measured performance thresholds. Implied coefficients range from 0.17 to 0.89. A shared fit gives log-scale R² of 0.72 and systematically overestimates MLP tolerance and underestimates attention tolerance. The six subsequent seeds use a separately fixed five-model coefficient. [Tables 25–26, p. 27](https://openreview.net/pdf?id=zaBYeZd24c#page=27) show dramatic rescue on GSM8K, including Huginn w3a from 3 to 40 on 100 problems. The last sixteen of 32 loops use BF16 there. Ouro can deteriorate even in BF16.

## The decisive reviewer interventions

[LXVH, 3](https://openreview.net/forum?id=zaBYeZd24c&noteId=ZEAQUdpZrt) proposed fixing the count of each precision and reversing their order, asked about real activation quantization and suggested GPTQ might increase weight error while reducing output distortion. The [authors' experiment](https://openreview.net/forum?id=zaBYeZd24c&noteId=Dlp4RVc3mG) used sixteen coarse and eight 8-bit steps. On MLP w4t, putting the precise steps last scores 69.3 versus 8.7 first. HRM w2g32 reverses that order, 41.7 versus 47.6. Its gain from eight accurate initial steps remains 30.8 points after 256 compressed steps. This suggests persistent dependence on early trajectory choice. GPTQ increases MLP w3g32 weight distance from 0.205 to 0.239 yet cuts push from 0.422 to 0.109. Actual W4A4 performance depends acutely on clipping. On Maze the maximum gives 0 and the 99.99th percentile 82.2. [LXVH remained positive](https://openreview.net/forum?id=zaBYeZd24c&noteId=lAmWziSCYF).

[CjDC, 4](https://openreview.net/forum?id=zaBYeZd24c&noteId=pLbJHAGqBH) valued the failed-prediction record and asked about scale and hardware. The [reply](https://openreview.net/forum?id=zaBYeZd24c&noteId=mVDAhjCSw8) reports no accessible comparable 70B model. The [joint response](https://openreview.net/forum?id=zaBYeZd24c&noteId=RB5753dfx3) finds loop count predicts measured answer energy within about 1% at the median on two devices. Its precision comparisons cover FP16 on Jetson and INT8 on Raspberry Pi. They leave mixed low-bit switching, cache behavior and residence of two copies unmeasured. The GPTQ comparison also includes sampling.

[Yfef, 3](https://openreview.net/forum?id=zaBYeZd24c&noteId=uLVFMnmdWf) asked for the obvious deployment alternatives with identical halting. [Table 3, p. 8](https://openreview.net/pdf?id=zaBYeZd24c#page=8) averages 75.8 versus 61.1 at 16.1 versus 55 modeled compressed-loop units, largely rescuing collapsed formats. [Appendix H, pp. 29–31](https://openreview.net/pdf?id=zaBYeZd24c#page=30) shows the broader controller with full-precision finishing selects some puzzles for refinement and others for none in just two of 24 configurations. A separate equal-count test does find a 1.9-point benefit from choosing which puzzles to finish.

The [rebuttal](https://openreview.net/forum?id=zaBYeZd24c&noteId=d3WJpurdmr) changes the recommendation. At budget 16 on the twenty Sudoku configurations, the controller scores 74.5 while reading 39.8 bits per weight per puzzle and storing 11.55. A single w8c copy with halting scores 75.2 at 43.0 read and 8 stored. A single w4c copy with halting scores **80.2 at 37.4 read and 4 stored**. This comparison uses a different budget from Table 3. [Yfef maintained support](https://openreview.net/forum?id=zaBYeZd24c&noteId=bqTOqYyQM2).

## Textbook verdict

The [chair](https://openreview.net/forum?id=zaBYeZd24c&noteId=8gB3pknnXr) records three positive recommendations after rebuttal and two later discussion participants agreeing to rejection. The primary concern was the difficulty of auditing many compressed experimental summaries. The analogy and dominated controller also mattered. Retain the precision-order experiment and the distinction between convergence and correctness. First establish the best surviving single format with halting. Then move a fixed high-precision window through the trajectory and measure persistent answer changes, reversals, energy and storage. Early intervention may select a durable trajectory while late intervention repairs a displaced endpoint.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [LXVH](https://openreview.net/forum?id=zaBYeZd24c&noteId=ZEAQUdpZrt) | 80 | substantive | Proposes equal-count order reversal and predicts a GPTQ counterexample. Returns to discuss the new loop results. Assistance cannot be ruled out. |
| [CjDC](https://openreview.net/forum?id=zaBYeZd24c&noteId=pLbJHAGqBH) | 60 | substantive | Values the record of failed predictions and asks about hardware and scale. The questions do not specify a causal test. |
| [Yfef](https://openreview.net/forum?id=zaBYeZd24c&noteId=uLVFMnmdWf) | 70 | substantive | Gives the simple format the same halting policy. That matched comparison changes the deployment choice, though the acknowledgment is brief. |

<!-- checked pages=1-31 reviews=all discussion=all -->
