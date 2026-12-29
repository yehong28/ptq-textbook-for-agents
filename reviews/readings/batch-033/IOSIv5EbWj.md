# InnoComm — Learning Decision-Relevant Latent Messages for Multi-Agent Language Models

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=IOSIv5EbWj#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=IOSIv5EbWj) · [Chair](https://openreview.net/forum?id=IOSIv5EbWj&noteId=Ym1yOOv9NY) · [Reject](https://openreview.net/forum?id=IOSIv5EbWj&noteId=cpfZxKmqXj)

## Improving a protocol that still loses to text

Each sender observes one report and a public question. A frozen encoder produces contextual states that a learned codec compresses into 128-dimensional slots. A one-slot message uses 14 header bytes, a four-byte scale and 128 INT8 bytes. Serialized messages undergo deterministic ordering, preserving duplicates. A shared decoder expands them into receiver memory. Training combines task supervision with agreement to a frozen full-bank receiver (pp. 4–5, 12–14). Changing the slot count requires requantizing the selected prefix.

The tasks derive from FEVEROUS and MuSiQue annotations. They ask for candidate decisions, including whether a question is answerable. Some rows change unobserved roles while holding all visible inputs fixed, creating irreducible ambiguity with one quarter of the affected source weight (pp. 11–12). No-evidence and report-replacement controls support content use despite that ambiguity (Table 9, p. 15).

The four-slot packet uses 1,429 bytes per request versus 1.506 million for raw FP16 states and lowers development negative log-likelihood (NLL) by 0.044 (Table 2, p. 7). A different experiment tunes the receiver adapter as well as the variable-rate codec. At one slot this lowers pooled NLL by 0.043 relative to codec-only continuation, with a paired interval [0.020, 0.064]. Most improvement comes from MuSiQue. The corresponding single-rate comparison crosses zero (Table 3).

## Three ways a clean ablation can fall short

[uYrq](https://openreview.net/forum?id=IOSIv5EbWj&noteId=USlnrGPeKU) identifies a cheaper and better alternative. Adapted prefix text under the same per-sender cap averages 367 bytes per request and scores 0.654, versus 397 bytes and 0.696 for the aligned packet (Table 15, p. 19). The mean-budget text mixture also wins. The reviewer asks for a setting where a packet earns its place against existing context compression, including transfer to open-ended tasks.

[4bT2](https://openreview.net/forum?id=IOSIv5EbWj&noteId=edUknkvCen) traces the independent 512-source confirmation to the uncompressed component. The final systems share 192 development sources per task for selection and evaluation. Source bootstrap intervals condition on that choice. Freeze both endpoints for one source-disjoint comparison. The reviewer also requests matched latency and memory. Table 16 excludes cold sender encoding and actual network transfer and times the earlier codec only.

[V88m](https://openreview.net/forum?id=IOSIv5EbWj&noteId=S96By7ZIxp) spots epoch zero for the shared codec-only continuation (Table 7, p. 14). A missing arm freezes that codec and trains only the 3.67M-parameter adapter. Without it, the benefit of allowing adapter adaptation is clearer than any need for joint learning. The aligned means also worsen slightly from 0.696 to 0.699 as slots increase (p. 17). This prompts a mechanism question, with little evidence of a reliable penalty.

## Give the baseline the same opportunity to learn

No reply is archived. The [chair](https://openreview.net/forum?id=IOSIv5EbWj&noteId=Ym1yOOv9NY) emphasizes text dominance and development reuse before [rejection](https://openreview.net/forum?id=IOSIv5EbWj&noteId=cpfZxKmqXj). Table 14 (p. 18) is the lesson worth keeping. Adaptation shifts prefix text from 0.825 to 0.654, reversing the apparent choice of channel.

4bT2 suspects insufficiently reviewed AI-assisted writing. The authors disclose language editing, literature retrieval and some programming assistance (p. 9). The review’s presentation concerns cannot establish further use.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [uYrq](https://openreview.net/forum?id=IOSIv5EbWj&noteId=USlnrGPeKU) | 60 | substantive | Checks both expected and hard-cap budget interpretations and asks which application would choose a packet. No direct latent baseline was tested. |
| [4bT2](https://openreview.net/forum?id=IOSIv5EbWj&noteId=edUknkvCen) | 70 | substantive | Separates endpoint selection from bootstrap variation and identifies exactly which component was confirmed. The AI-writing concern is unverified. |
| [V88m](https://openreview.net/forum?id=IOSIv5EbWj&noteId=S96By7ZIxp) | 70 | substantive | Uses the epoch-zero result to motivate a frozen-codec control and checks the direction of the rate curve. Tiny changes across budgets lack paired uncertainty here. |

<!-- checked pages=1-20 reviews=all discussion=all -->
