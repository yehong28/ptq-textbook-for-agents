# JPEG-LM — LLMs as Image Generators with Canonical Codec Representations

Coverage | Paper: pp. 1–17 of 17 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 5 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=Z7aq3djHZw#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=Z7aq3djHZw) · [Chair](https://openreview.net/forum?id=Z7aq3djHZw&noteId=mtVemtyyAn) · [Reject](https://openreview.net/forum?id=Z7aq3djHZw&noteId=pq0GZGY87A)

## Learning a file grammar and learning an image distribution

Two 7B autoregressive transformers trained from scratch predict compressed JPEG or AVC bytes, including a small vocabulary of frequent byte combinations. Some invariant JPEG headers are removed and restored (§3.2, footnote 7). The image model trains on 23 million 256×256 images at JPEG quality 25. The video proof of concept uses 15 frames at 256×144 and shows continuations from ten frames (§4, Fig. 5). Quantization happens inside codecs. The paper demonstrates a representation choice for visual generation.

## A reviewer finds a second compression step

[hMNX](https://openreview.net/forum?id=Z7aq3djHZw&noteId=1yxcxJLeaf) notices apparent JPEG artifacts in Fig. 2 even for models that should have avoided this encoding. The [authors confirm](https://openreview.net/forum?id=Z7aq3djHZw&noteId=M33mySLiVD) that the displayed comparisons were exported at low JPEG quality. They report original-quality evaluation and original prompts for other models, confirm standard rotary embeddings, and promise new figures. The figure issue weakens visual comparisons. There is no evidence here that the extra export affected FID.

[Further questioning](https://openreview.net/forum?id=Z7aq3djHZw&noteId=7i1f9JRpkZ) separates sequence length and decoder reliability. The [reply](https://openreview.net/forum?id=Z7aq3djHZw&noteId=9I0i6Ned1p) gives about 4.3K, 8.7K and 16K tokens at qualities 25, 70 and 90, respectively. Page 4 gives roughly 5K in training and a packed window of 12K. The authors state that visibly corrupted images entered FID, completely unreadable outputs were never encountered and missing end markers were appended. This establishes feasibility under a recovery procedure. A claim about learned file syntax needs the fraction of raw generations that pass strict decoding before recovery. Report both that fraction and the quality of what users actually see.

## Which comparison supports superiority?

[VnZm](https://openreview.net/forum?id=Z7aq3djHZw&noteId=q6sduuwr7O) challenges the reliance on prefix completion, the advantage over arbitrary-mask diffusion baselines, and the extrapolation to joint language modeling. The [reply](https://openreview.net/forum?id=Z7aq3djHZw&noteId=J70K3H4Utn) explains shape control via headers and patch separators and prioritizes pure visual modeling. Table 3 does include unconditional sampling, correcting part of the criticism. It gives FID 121.35 against 155.51 on a held-out sample from the training distribution. [VnZm remains unconvinced](https://openreview.net/forum?id=Z7aq3djHZw&noteId=1Q5rsYQwit). The [chair](https://openreview.net/forum?id=Z7aq3djHZw&noteId=mtVemtyyAn) seeks standard unconditional or class-conditional protocols and a clearer title. The abstract already specifies training from scratch.

[YdAt](https://openreview.net/forum?id=Z7aq3djHZw&noteId=h4uTqbZEEQ) asks for modern autoregressive comparisons, conditioning and decoding costs. The [authors](https://openreview.net/forum?id=Z7aq3djHZw&noteId=YCuUpmSKgS) explain the controlled comparison with one VQ tokenizer and defer other systems. The models share training images and parameter count, but 1,024 VQ tokens versus roughly 5,000 JPEG tokens per image change both compute and available detail.

[U4DX](https://openreview.net/forum?id=Z7aq3djHZw&noteId=V080pCRgFR) raises texture, diffusion and video scalability. The [reply](https://openreview.net/forum?id=Z7aq3djHZw&noteId=4UymOMfcRL) cites favorable prompt fractions. Table 1 reverses the diffusion comparison at 25% prompt. Fig. 4 relates FID differences to class frequency proxies. Table 4 perturbs object size. Neither directly tests whether rare details survive because the codec is independent of training data. Match bitrate and decoding cost separately, then measure detail preservation before fitting either generator and after sampling.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [hMNX](https://openreview.net/forum?id=Z7aq3djHZw&noteId=1yxcxJLeaf) | 80 | substantive | Spots unexpected artifacts in the baselines, confirms a display confound and follows through on malformed outputs. The actual corruption rate remains unmeasured. |
| [VnZm](https://openreview.net/forum?id=Z7aq3djHZw&noteId=q6sduuwr7O) | 70 | substantive | Distinguishes prefix completion from arbitrary masks and asks how shapes are tracked. Overstates the absence of unconditional results. |
| [YdAt](https://openreview.net/forum?id=Z7aq3djHZw&noteId=h4uTqbZEEQ) | 60 | mixed | Names relevant newer systems and asks about compression and decoding tradeoffs. Switching architecture would do little to isolate the codec effect. |
| [U4DX](https://openreview.net/forum?id=Z7aq3djHZw&noteId=V080pCRgFR) | 50 | mixed | Identifies fidelity and video limitations, but the broad diffusion comparison needs a specific protocol and several questions concern future extensions. |

<!-- checked pages=1-17 reviews=all discussion=all -->
