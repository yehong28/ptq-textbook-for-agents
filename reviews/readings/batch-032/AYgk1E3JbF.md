# PRQuant | Does selecting a target change which targets need help?

[Submission](https://openreview.net/pdf?id=AYgk1E3JbF#page=1) · 2027 · [Rejected](https://openreview.net/forum?id=AYgk1E3JbF&noteId=mJNkSrubtO) · All extracted pp. 1–12 including Appendix A. Three reviews, nine replies, [discussion reminder](https://openreview.net/forum?id=AYgk1E3JbF&noteId=UkKhmYJyve), chair and decision. The chair mentions one subsequent reviewer assessment absent here. Revised Appendices B and C are represented by author replies.

## The reason to change the layout

[Equations 1–3](https://openreview.net/pdf?id=AYgk1E3JbF#page=4) move some activation range onto the weights. Find the input columns of the down projection that now quantize poorly. Reorder the two upstream projections to emit these channels together. Append a low-bit copy of the selected weight residuals. At inference, copy the corresponding *already quantized* activations and scales, then multiply once along a longer reduction dimension. The copy is exact relative to separately quantizing the appended blocks when the boundaries align and scales match. [Algorithm 1](https://openreview.net/pdf?id=AYgk1E3JbF#page=5) therefore trades extra arithmetic and storage for regular execution. Attention stays MXFP8. This is a targeted FFN improvement.

## Check the same units twice

[ww4E](https://openreview.net/forum?id=AYgk1E3JbF&noteId=keqhMgSp19) spots that the ranking itself depends on neighbors sharing a scale. Sorting channels changes those neighbors. [Figure 2](https://openreview.net/pdf?id=AYgk1E3JbF#page=7) compares final reconstruction with and without permutation. The [reply](https://openreview.net/forum?id=AYgk1E3JbF&noteId=MTDYGMPy5W) clarifies that the latter refits the scaling exponent, selects its own channels and gathers them. That tests complete pipelines. It cannot determine what happened to the originally unprotected channels.

In the new comparison the identities and scales for the initial transformation stay fixed. Before compensation, the protected sixth of the channels accounts for 33.15% of weight error before regrouping and 39.33% after. Total squared error **and** the unprotected share fall in every layer. Their product therefore falls in every layer. That conclusion is stronger than a comparison of two averages. It still permits individual channels to become much worse. Plot the paired error changes for the original unprotected set, then compare the top-k membership again after regrouping. A larger selected share alone does not establish the original ranking remains optimal.

[The width sweep](https://openreview.net/forum?id=AYgk1E3JbF&noteId=Sw1Ts3dLiS) gives 89.89, 89.90 and 89.88 on Qwen3-30B at 64, 128 and 256 columns. At 1,024 rows the operator takes 16.26, 17.20 and 23.26 microseconds. These are the same five tasks used for reporting, with no clear independent selection split. The [added GPQA result](https://openreview.net/forum?id=AYgk1E3JbF&noteId=ZXa2i0IYSW) favors compensation by 2.93 points on 30B. The note does not specify generated reasoning lengths. Timing long outputs is a different test.

## Which boundary reverses the result?

[1RWn](https://openreview.net/forum?id=AYgk1E3JbF&noteId=5C0LM1JWix) requests both implementations. [At 4,096 rows on 4B](https://openreview.net/forum?id=AYgk1E3JbF&noteId=tW2ksCgWwV), emitting duplicate channels directly saves 13.22 microseconds in the down projection but costs 39.55 extra across the FFN. This reverses because upstream projections expand too. Even the general preference for online copy has an exception in that table. At 512 rows the offline FFN takes 95.10 versus 96.17 microseconds. The [layout defense](https://openreview.net/forum?id=AYgk1E3JbF&noteId=bGJ1f2hNKJ) and [scope reply](https://openreview.net/forum?id=AYgk1E3JbF&noteId=kfPb1HbaSS) justify the focus without measuring full-model extension. A permutation commutes with a shared elementwise activation even in an ungated FFN. Moving arbitrary positive rescaling through a nonlinear activation requires a separate argument.

[PGAK](https://openreview.net/forum?id=AYgk1E3JbF&noteId=NvQlpWoDZz) asks who pays after export. The [4.4 GiB](https://openreview.net/forum?id=AYgk1E3JbF&noteId=FAKtU3ZJmG) figure measures accelerator workspace during quantization. [Extra payload](https://openreview.net/forum?id=AYgk1E3JbF&noteId=1GoTWU1Gy2) for 30B is 0.80 GiB across all experts. [Tables 3–4](https://openreview.net/pdf?id=AYgk1E3JbF#page=9) show batch 16 at 2,048 input tokens paying 716.8 versus 529.8 ms for the first token, then 15.6 versus 15.2 ms per subsequent token. The [native path](https://openreview.net/forum?id=AYgk1E3JbF&noteId=hvslsrlx3e) is reported on Ascend. Blackwell projections are conjectures. The [chair](https://openreview.net/forum?id=AYgk1E3JbF&noteId=qRKJNaqdQi) credits the fixes but questions generality, prefill cost and independence of width selection.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [ww4E](https://openreview.net/forum?id=AYgk1E3JbF&noteId=keqhMgSp19) | 70 | substantive | Anticipates the selection feedback and specifies the fixed-identity comparison before repair. The acknowledgment mentioned by the chair is unattributed. |
| [PGAK](https://openreview.net/forum?id=AYgk1E3JbF&noteId=NvQlpWoDZz) | 60 | substantive | Separates extra deployed bytes from temporary calibration costs and asks for the copy versus multiply breakdown. No independent hardware check. |
| [1RWn](https://openreview.net/forum?id=AYgk1E3JbF&noteId=5C0LM1JWix) | 60 | mixed | Elicits the reversal between operator and FFN timing. The blanket exclusion of non-gated networks overlooks the distinction between permutation and scaling. |

<!-- checked pages=1-12 reviews=all discussion=all -->
