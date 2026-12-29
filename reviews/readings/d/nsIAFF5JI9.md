# One Token Owns the Calibration Hessian · Can a defect be common and the failure rare?

[ICLR 2027 manuscript](https://openreview.net/pdf?id=nsIAFF5JI9#page=1) · [Decision](https://openreview.net/forum?id=nsIAFF5JI9&noteId=XM6sAYsPRc) · [Research taste](../../taste.md)

## Three different denominators

[Table 16](https://openreview.net/pdf?id=nsIAFF5JI9#page=30) distinguishes 28 models measured for the premise, 18 quantized in the corrected census, and 17 of those 18 with a down projection dominated by the first token. At the most dominated projection, all 26 of 28 with such a sink meet the authors' imbalance criterion. Fourteen of the 17 quantized sink models show elevated template-position error. Only **two of the 18** lose over 20 IFEval points to round-to-nearest on short C4 documents at three bits. One other model crosses that threshold with C4 windows. A model with a round-to-nearest baseline of 13% cannot meet a 20-point absolute drop test. [Appendix B.4](https://openreview.net/pdf?id=nsIAFF5JI9#page=19) flags five low baselines where the rule has little power and a single main draw per model. These counts describe a protocol, not population prevalence.

The authors' point is that the usual validation can tell the wrong story. On Qwen2.5-14B, [Table 5](https://openreview.net/pdf?id=nsIAFF5JI9#page=24) compares RTN with the reference GPTQ act-order loop. Perplexity improves from 9.26 to 7.66 and MMLU from 69.8 to 73.9, while IFEval falls from 69.7 to 42.6 and GSM8K from 81.7 to 17.3. Llama's perplexity does worsen (15.5 to 22.4). The two models do not hide the defect equally well. Tasks that elicit generated responses through a chat template expose a failure that a choice among four logits on another prompt can miss.

## What the intervention establishes

[Theorem 1](https://openreview.net/pdf?id=nsIAFF5JI9#page=7) separates the first-position contribution to a damped reconstruction matrix. A large input can concentrate almost all of its trace on a token whose output contributes little to measured loss sensitivity. The low-rank term redirects rounding errors. This is exact stepwise under the rank-one premise, an approximation for Qwen where there is no literal BOS ([Appendix A](https://openreview.net/pdf?id=nsIAFF5JI9#page=14)). Predicting *where* the accumulated damage appears is harder. The simple overlap rule recovers only 0.11 of the Llama template positions. A higher measured readout based on the damaged weight row is retrospective. The block-diagonal loss approximation also fails there. [Table 3](https://openreview.net/pdf?id=nsIAFF5JI9#page=20) preserves the rejected predictions.

[Tables 10–11](https://openreview.net/pdf?id=nsIAFF5JI9#page=26) and [Table 15](https://openreview.net/pdf?id=nsIAFF5JI9#page=29) distinguish four experiments.

1. Re-round just the layer-1 down projection in the collapsed Llama. IFEval rises from 15.5 to 62.2. Keeping five large rows in full precision gets only 17.4. This localizes a repair without proving which individual weights are responsible.
2. Put that matrix into a full-precision Llama. IFEval stays at 76.4 against 76.8. Put it into a window-calibrated GPTQ model and 64.5 becomes 17.4. The same donor has different effects.
3. Start with RTN Llama at 56.5. The layer-0 and layer-1 matrices individually yield 54.3 and 52.8. Together they yield 13.9. The additive prediction on this score is 50.6. In Qwen a single matrix suffices in the RTN background. For Mistral the two matrices fail to reproduce the collapse even though all fourteen from the first two layers do.
4. Use a healthy Llama draw as donor. Its pair still collapses RTN to 15.8. Transfer all fourteen matrices and it reaches 52.5. With the failing donor those same two transfers score 13.9 and 15.2. The other twelve change the outcome collectively. Whether their errors actively oppose the pair at the relevant positions remains an inference.

## Why implementation details changed the explanation

[Appendix B.2](https://openreview.net/pdf?id=nsIAFF5JI9#page=18) discloses that the second per-layer call could attend to a stale pre-quantization cache. Removing the cache and comparing propagated activations to full model execution gave bitwise agreement on three models. The foreign-matrix transplant into the window model moved from a mild loss at 56.7 to collapse at 17.4. The headline failure survived a correction that **reversed a mechanistic inference**. Keep the history of which controls were rerun. Sixteen models quantized only before this change were excluded from the quantization census.

[Tables 1–2](https://openreview.net/pdf?id=nsIAFF5JI9#page=17) also disprove a prediction about a library default. Its sampling shape and the paper's act-order loop together can fail. GPTQModel 5.6.12's complete default groups columns differently and gets 64.6 on Llama using 128 rows. Inside that library, turning on act-order gives 16.6. The original reference random-offset draw differs from the paper's window cut at the start of a document. The reported runs simulate low precision on the grid.

## Reviews and disposition

* [dkD9](https://openreview.net/forum?id=nsIAFF5JI9&noteId=DxXrUvV1VR) credited intervention evidence but noticed the **one-BOS control** tested an old checkpoint and left repairs and transplants untested. The chat template and tokenizer both add a beginning token on Llama and Mistral. The reviewer wanted a corrected-loop check, a positive test for opposing neighbor errors and an end-to-end LLM Compressor run.
* [nLQZ](https://openreview.net/forum?id=nsIAFF5JI9&noteId=NMgxNJ5axQ) praised the advance failures, corrected code and distinction between local and behavioral damage, yet gave a 2. The missing selection rule for repairs is substantive. A position-independent positive output factor leaves the continuous compensation unchanged for a fixed rounded column. Token weighting can move it. Weighting by the squared output-gradient norm alone still gives the initial token 98.4% of trace on Llama. Dividing by input energy is an extra modeling choice, normalized per sample in the implementation. [Table 6](https://openreview.net/pdf?id=nsIAFF5JI9#page=24) shows normalization alone works for Llama and Qwen but fails for Mistral, where adding a simple position prior helps. The reviewer also correctly distinguishes a single-group GuidedQuant comparison from testing its grouped version.
* [weRc](https://openreview.net/forum?id=nsIAFF5JI9&noteId=hQYwkAB5Ge) valued the warning and remedy and wanted newer methods and vision-language models. The review's broad phrasing about four-bit collapses exceeds the evidence. [Table 14](https://openreview.net/pdf?id=nsIAFF5JI9#page=28) and the census show smaller four-bit losses. Four repaired collapse settings refer to **three-bit** model–protocol pairs, and several other failing configurations never received the repair.
* The [authors' closing message](https://openreview.net/forum?id=nsIAFF5JI9&noteId=ky1i8YUvKi) refers to individual responses and a revision absent from these archived notes. The [chair](https://openreview.net/forum?id=nsIAFF5JI9&noteId=LQ5zqfrHYI) reports checking end-to-end LLM Compressor, grouped GuidedQuant and single-BOS additions, with no subsequent reviewer comments. Their numerical outcomes cannot be recovered here. The chair credits the warning and causal evidence and requests run variation. The [decision](https://openreview.net/forum?id=nsIAFF5JI9&noteId=XM6sAYsPRc) is acceptance.

A repair is a separate adoption decision. [Table 12](https://openreview.net/pdf?id=nsIAFF5JI9#page=27) gives Llama 54.8 on GSM8K for the weighted objective versus 63.2 for re-rounding the two down projections. Weighting also raises peak 8B memory from 18.8 to 28.0 GB. On healthy models its change against GPTQ ranges from −5.6 to +13.9 IFEval points. A useful warning can survive a cheaper competing remedy.

## What transfers

Use each healthy counterexample twice. First ask if it lacks the predicted defect. Then transfer its suspect component into a common background and test whether its neighbors were protecting it. If a code correction changes one transfer, rerun the explanatory chain as carefully as the headline result. Compare [a verifier study where the main effect itself disappeared](../batch-001/34MhzBZmew.md).

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [dkD9](https://openreview.net/forum?id=nsIAFF5JI9&noteId=DxXrUvV1VR) | 70 | substantive | Notices that a tokenization control covers an older checkpoint while the proposed repairs and transplants remain untested. |
| [nLQZ](https://openreview.net/forum?id=nsIAFF5JI9&noteId=NMgxNJ5axQ) | 60 | substantive | Recognizes negative results and asks for a rule that can select repairs prospectively. The decision rationale survives without the missing responses. |
| [weRc](https://openreview.net/forum?id=nsIAFF5JI9&noteId=hQYwkAB5Ge) | 50 | mixed | Relevant breadth request alongside an overgeneralization about four-bit failures. The record gives little direct evidence about drafting. |

<!-- checked pages=1-30 reviews=all discussion=all -->
