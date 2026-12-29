# DeCodec: Rethinking Audio Codecs as Universal Disentangled Representation Learners
Coverage | Paper: archived extracted text pp. 1–17 of 17 including appendices. Figure images and separate revisions excluded | Reviews: 5/5 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=4hkMvkzai5) · ICLR 2026 · [Rejected](https://openreview.net/forum?id=4hkMvkzai5&noteId=aNpkCK8Uf8)

## Successful swaps can leave information behind

This trained codec is adjacent to weight PTQ. The question is whether one representation lets callers preserve, remove or replace independently meaningful components. [Sections 3.1–3.6, pp. 4–6](https://openreview.net/pdf?id=4hkMvkzai5#page=4) start with additive, independent speech and background. A convolutional recurrent encoder feeds two learned linear branches penalized for nonorthogonal outputs. Separate residual vector quantizers encode them. Training asks the decoder to reconstruct speech from mixture one plus background from mixture two. Clean HuBERT layer-nine features guide the first speech codebook. Later speech codebooks are intended to capture paralinguistic detail.

Two different claims need evidence. The decoder might let callers choose which background to hear, while the speech codes still reveal the original environment. For example, the speech branch could store both speech and a noise label in its own coordinates and the decoder could ignore the label. Even perfectly orthogonal branches and perfect swaps would permit this. [Equations 5–6](https://openreview.net/pdf?id=4hkMvkzai5#page=5) penalize an output inner product without establishing complementary, idempotent projectors. [Equations 13–16](https://openreview.net/pdf?id=4hkMvkzai5#page=6) also assume a shared intermediate point for a vector-valued mean-value calculation. Correct decoded differences would still allow unused information in the codes.

## What the measurements actually support

[Tables 1–2](https://openreview.net/pdf?id=4hkMvkzai5#page=7) show a workable noisy-speech system. Noncausal reconstruction achieves 5.21 dB noisy SDR versus EnCodec’s 4.88, using 4+4 versus 6 kbps. Real-recording enhancement gets 3.13 overall DNSMOS versus SELM’s 3.12. Background improves from 3.44 to 3.99, while speech falls from 3.59 to 3.45. No interval establishes a reliable overall lead.

[Tables 3–4](https://openreview.net/pdf?id=4hkMvkzai5#page=9) separate three goals. Combining projection and swap training raises isolated background SDR from below −10 dB for either alone to .49 dB. Adding semantic guidance to this causal combination moves background SDR down to −1.11 and speech SDR from 7.90 to 5.70, while downstream recognition WER improves from 41.9 to 25.8. Voice conversion still incurs 50.46% WER, versus 52.73% for the denoising cascade. Recognition, separated waveform quality and converted intelligibility therefore deserve separate evaluation.

## The reviews as experiments

- [2GYe](https://openreview.net/forum?id=4hkMvkzai5&noteId=TmKoxESzrE) asks for music, isolated sounds, scale beyond 700 hours, UniCodec and FACodec, and a stronger conversion model such as CosyVoice2. The high absolute WER supports the concern about practical conversion. A timing-aligned reference experiment could check the authors’ explanation.
- [wCbP](https://openreview.net/forum?id=4hkMvkzai5&noteId=hHLtN6fPTr) identifies prior work by Omran and Bie, asks for statistical support and rejects a biological analogy as evidence. [Section 4.1](https://openreview.net/pdf?id=4hkMvkzai5#page=7) does identify enhancement baselines, with results imported from another paper. A paired comparison remains preferable.
- [Dn8e](https://openreview.net/forum?id=4hkMvkzai5&noteId=8UsyxYK2UF) identifies decoder compensation and the need to measure residual information. Its blanket statements about absent real recordings and listening tests overlook Table 2 and [Appendix G](https://openreview.net/pdf?id=4hkMvkzai5#page=16), where ten volunteers rate TTS. Those tests still leave the branch independence claim open. [Appendix A](https://openreview.net/pdf?id=4hkMvkzai5#page=13) lists semantic guidance among the training losses but gives it two different weights.
- [JEhp](https://openreview.net/forum?id=4hkMvkzai5&noteId=PRcHQJDdJ0) proposes singing with correlated accompaniment, which directly tests the independent-source premise. Match training data and total rate against gradient reversal and alternative encoders. The [small speaker visualization](https://openreview.net/pdf?id=4hkMvkzai5#page=14) uses five examples per speaker for five speakers. It cannot establish complete removal of speaker identity.
- [qv8a](https://openreview.net/forum?id=4hkMvkzai5&noteId=hmwRJzHd2x) asks whether separation sacrifices shared acoustic cues, cites audible distortion and requests downstream latency, memory and DAC in TTS. [Appendix B](https://openreview.net/pdf?id=4hkMvkzai5#page=13) implies 50 frames per second × eight 10-bit indices per branch. Compare branch-only transmission at 4 kbps with the combined 8 kbps system. Resolve the BRVQ/NRVQ naming discrepancy first.

No author reply is archived. The [chair](https://openreview.net/forum?id=4hkMvkzai5&noteId=WZA0N8qUIk) maintained scope, premise and comparator objections. **Keep the swap as a functional test.** Also measure how well a held-out probe recovers the original background from speech codes when the same utterance appears in multiple environments. Run the converse for speaker leakage. [Appendix I](https://openreview.net/pdf?id=4hkMvkzai5#page=17) discloses author use of DeepSeek-V3 for prose editing.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [2GYe](https://openreview.net/forum?id=4hkMvkzai5&noteId=TmKoxESzrE) | 60 | substantive | Connects the conversion WER and demo quality to a stronger comparator. Scale concerns are untested. |
| [wCbP](https://openreview.net/forum?id=4hkMvkzai5&noteId=hHLtN6fPTr) | 60 | substantive | Names two directly relevant antecedents and asks for uncertainty. References to enhancement baselines are already in the protocol. |
| [Dn8e](https://openreview.net/forum?id=4hkMvkzai5&noteId=8UsyxYK2UF) | 50 | mixed | Identifies decoder compensation as a rival explanation. Misses the real-recording results and TTS listening study. |
| [JEhp](https://openreview.net/forum?id=4hkMvkzai5&noteId=PRcHQJDdJ0) | 70 | substantive | Singing with accompaniment directly challenges the independence assumption, and the bitrate comparison is concrete. No corresponding trial is available. |
| [qv8a](https://openreview.net/forum?id=4hkMvkzai5&noteId=hmwRJzHd2x) | 70 | substantive | Connects isolated-channel distortion and bitrate to a downstream cost question. Shared acoustic properties by themselves do not preclude a useful latent split. |

<!-- checked pages=1-17 reviews=all discussion=all -->
