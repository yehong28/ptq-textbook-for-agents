# RepCodec — A Speech Representation Codec for Speech Tokenization

Coverage | Paper: pp. 1–15 of 15 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 4 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=LfDUzzQa3g#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=LfDUzzQa3g) · [Chair](https://openreview.net/forum?id=LfDUzzQa3g&noteId=HudRchC5EC) · [Reject](https://openreview.net/forum?id=LfDUzzQa3g&noteId=muyv80ydz8)

Audio samples mentioned in the rebuttal were outside the text archive and were not evaluated.

## Which information should a speech token preserve?

RepCodec trains a convolutional codec to reconstruct pretrained speech features. The regular configuration keeps 50 frames per second, selects one of 1,024 codes at each frame and updates centroids with an exponential moving average (§3, pp. 4–6, Table 4). The nominal rate is 500 bits per second. At the same rate on HuBERT large layer 18, decoder-only transcription yields 4.02% word error against 5.00% for k-means and 5.19% for direct vector quantization (Table 7, p. 14). The direct quantizer receives 50,000 training steps versus 200,000 for RepCodec (B.1). Equal rate leaves learning cost and temporal context unmatched.

[6oit](https://openreview.net/forum?id=LfDUzzQa3g&noteId=ddLmeEcp5y) questions novelty over SoundStream, the schematic, Eqs. 5 and 7, loss weights and the resynthesis metric. The [authors](https://openreview.net/forum?id=LfDUzzQa3g&noteId=QHa7uMmfTW) emphasize a result about phone-normalized mutual information. In Fig. 4, transcription improves even while phone correspondence falls. Their weight sweep in Table 8 moves word error from 2.91 to 2.83 while reconstruction error fluctuates slightly. This small sweep cannot rank the metrics universally. [6oit increases from 3 to 5](https://openreview.net/forum?id=LfDUzzQa3g&noteId=oovtDOOrnu).

[gJKh](https://openreview.net/forum?id=LfDUzzQa3g&noteId=zZTQwfoOTf) asks about meaning, retained speaker identity, failed clustering on Whisper, undefined symbols and reference scores. The [reply](https://openreview.net/forum?id=LfDUzzQa3g&noteId=BLsGAMdgVW) identifies 2.5% as the original-speech score in prior work and suggests different encoder objectives matter. Speaker similarity of 0.764 versus 0.771 for k-means in a conversion pipeline cannot exclude speaker information in the tokens themselves. [gJKh concludes](https://openreview.net/forum?id=LfDUzzQa3g&noteId=krnkVmLwgv) with no further questions.

[wBo4](https://openreview.net/forum?id=LfDUzzQa3g&noteId=wNNyGJg74u) asks for pitch, similarity, human ratings and downstream language modeling. The [reply](https://openreview.net/forum?id=LfDUzzQa3g&noteId=IRCXeP5kim) reports better pitch errors and mean opinion score but repeats those same similarity numbers under LJSpeech resynthesis. The similarity column actually favors k-means despite the claim of gains throughout. [wBo4 maintains the rating](https://openreview.net/forum?id=LfDUzzQa3g&noteId=02JRucYOLZ) over missing speech language modeling. [XznZ](https://openreview.net/forum?id=LfDUzzQa3g&noteId=1gV47tjQkU) suggests zero-shot synthesis and SpeechTokenizer. The [authors](https://openreview.net/forum?id=LfDUzzQa3g&noteId=ZRZIItLfZL) distinguish phoneme and acoustic interfaces and defer experiments. [XznZ remains positive](https://openreview.net/forum?id=LfDUzzQa3g&noteId=spPokOMWN7).

## Predict tokens or read them?

The [chair](https://openreview.net/forum?id=LfDUzzQa3g&noteId=HudRchC5EC) objects to inferring semantics from transcription. Table 7 contains a sharper warning. Predicting both speech tokens and transcript raises RepCodec's data2vec word error from 2.87 to 6.77. A representation can be easy to read while expensive to predict. Hold bitrate and decoder compute fixed and test spoken continuation, meaning distinctions and speaker predictability separately before claiming that better reconstruction preserves just the useful content.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [6oit](https://openreview.net/forum?id=LfDUzzQa3g&noteId=ddLmeEcp5y) | 70 | substantive | Checks equations and elicits a loss-weight test, then explicitly revises the score. Gives limited detail about which evidence changed the judgment. |
| [gJKh](https://openreview.net/forum?id=LfDUzzQa3g&noteId=zZTQwfoOTf) | 70 | substantive | Identifies speaker leakage as a distinct issue and asks why encoder choice matters. Accepts an indirect test. |
| [wBo4](https://openreview.net/forum?id=LfDUzzQa3g&noteId=wNNyGJg74u) | 70 | substantive | Separates acoustic fidelity from utility for spoken language modeling in follow-up. Leaves the similarity discrepancy unresolved. |
| [XznZ](https://openreview.net/forum?id=LfDUzzQa3g&noteId=1gV47tjQkU) | 60 | mixed | Identifies an adjacent tokenizer and practical synthesis setting. Their interfaces need reconciliation for a fair comparison. |

<!-- checked pages=1-15 reviews=all discussion=all -->
