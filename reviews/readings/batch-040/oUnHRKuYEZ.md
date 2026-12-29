# Few Bits, One Law — Toward W2A4KV2

Coverage | Paper: pp. 1–31 of 31 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 8 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=oUnHRKuYEZ#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=oUnHRKuYEZ) · [Chair](https://openreview.net/forum?id=oUnHRKuYEZ&noteId=TirueaIwiI) · [Reject](https://openreview.net/forum?id=oUnHRKuYEZ&noteId=pswXn4qSgQ)

## Four different claims about one frozen table

CanonQ asks whether a quantizer can be designed once and the model trained to operate through it. A fixed signed Hadamard transform and permutation mix each source, energy normalization sets its scale and Gaussian-reference levels quantize the result. Sources literally share a table only at matching rate and tuple dimension. All reported activation and cache paths are scalar. Weight tuples can vary (pp. 3–4, 16). These are QAT results with up to 31.5B tokens. The labels describe indices. With one 16-bit factor per group, the nominal two-bit weights and cache cost 2.125 and 2.25 bits per scalar before other overheads (Table 5).

On LLaMA3-1B, ParetoQ slightly leads CanonQ-W-d2 on weight-only perplexity, 12.66 versus 12.86. At W2A4KV2, CanonQ-Omni-d1 reaches 15.42 versus 90.57 for ParetoQ extended with uniform activations and caches (Tables 1–2). The original dynamic baseline uses 15 and three active levels versus 16 and four. Turning on the canonical W2A4 codec without adaptation yields perplexity 7,043.43 (Table 7, p. 19). Joint adaptation matters. The separate coding and math results use weight-only compression and GSM8K-guided selection (pp. 17–18).

## What changes when the alternative improves?

[kccg](https://openreview.net/forum?id=oUnHRKuYEZ&noteId=Z49I74HdDC) asks whether rotations explain the gain and what training costs. At [120K matched updates](https://openreview.net/forum?id=oUnHRKuYEZ&noteId=Yc4iLU3mjD), rotation raises accuracy by 11.49 points under Gaussian levels and energy scaling. With rotation and energy fixed, Gaussian levels add 1.07 over full-cardinality uniform. Under uniform levels and absmax, rotation raises accuracy but worsens perplexity. These conditional effects cannot be added indiscriminately. CanonQ takes 2.07 seconds/update against 1.16 for the original baseline and 2.56 for a rotated one. No reassessment follows.

[9TCx](https://openreview.net/forum?id=oUnHRKuYEZ&noteId=JNUhTCbL89) objects to composite baselines, limited architecture coverage and missing deployment evidence. [A rotated comparator](https://openreview.net/forum?id=oUnHRKuYEZ&noteId=9xIHGqIn4v) shrinks the 240K accuracy advantage from 13.09 to 5.52 points. The authors add extended competitors, Qwen and MiniCPM results. W2 speed tests use randomly initialized shapes. They cannot verify the trained joint path. The review speculates about AI from presentation. Page 10 discloses ChatGPT editing. [9TCx holds](https://openreview.net/forum?id=oUnHRKuYEZ&noteId=YPpzJwSJpU) without explaining what remains after the reply, despite a [clarification request](https://openreview.net/forum?id=oUnHRKuYEZ&noteId=PpKI6DozUB).

## Reuse at evaluation versus freezing throughout training

[6ZCa](https://openreview.net/forum?id=oUnHRKuYEZ&noteId=90hoKsG1fi) asks why marginal alignment supports a joint Wasserstein bound. [Gradient cosines above 0.99 on average](https://openreview.net/forum?id=oUnHRKuYEZ&noteId=ETgwBA7Msw) support directional agreement. They leave gradient magnitude and convergence under AdamW unresolved. Appendix D.5 studies SGD on a smooth reference. [6ZCa explicitly distinguishes](https://openreview.net/forum?id=oUnHRKuYEZ&noteId=AEwgQTVBmW) evaluation-only refitting from learning the table during training.

[The follow-up](https://openreview.net/forum?id=oUnHRKuYEZ&noteId=793KiLIoRj) finds two-dimensional weight distortion 0.3257 versus 0.3548 for uniform-product coding. It also branches from one checkpoint already trained for 15K steps with frozen tables. After 5K more, freezing leads 51.38% to 49.54%. This tests the effect of allowing the codewords to move midway through training. A learned table trained from initialization with separately tuned updates remains an open comparison. The [chair rejects](https://openreview.net/forum?id=oUnHRKuYEZ&noteId=TirueaIwiI) over this evidence limit. [Revised appendices](https://openreview.net/forum?id=oUnHRKuYEZ&noteId=BTOGbdXyWq) C.1–C.8 are outside this archived PDF.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [kccg](https://openreview.net/forum?id=oUnHRKuYEZ&noteId=Z49I74HdDC) | 70 | substantive | Uses the intermediate weight-only control to locate a compound intervention and requests a concrete rotation control plus training trajectories. No subsequent interpretation is archived. |
| [6ZCa](https://openreview.net/forum?id=oUnHRKuYEZ&noteId=90hoKsG1fi) | 80 | substantive | After seeing the added diagnostics, identifies two still-distinct experiments on joint tuples and training-time table updates. The final branch went unassessed by this reviewer. |
| [9TCx](https://openreview.net/forum?id=oUnHRKuYEZ&noteId=JNUhTCbL89) | 60 | mixed | Correctly identifies the composite denominator and architecture gap. The AI inference lacks evidence and the follow-up offers no reason for maintaining the score. |

<!-- checked pages=1-31 reviews=all discussion=all -->
