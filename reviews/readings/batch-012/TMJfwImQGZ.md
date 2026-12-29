# Binary Semantic Indexing for Generative Retrieval

Coverage | Paper: pp. 1–31 of 31 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 15 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=TMJfwImQGZ#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=TMJfwImQGZ) · [Chair](https://openreview.net/forum?id=TMJfwImQGZ&noteId=5KFcQ0Jys5) · [Reject](https://openreview.net/forum?id=TMJfwImQGZ&noteId=HtKztikqGs)

## Does a shared index need a generator?

Binary Semantic Indexing (BSI) trains a retrieval encoder with continuous and quantized supervision. Each document gets a 256-bit code, packed into 32 byte-sized tokens. Pairs of tokens and their positions address posting lists. Global generates complete codes and extracts pairs from its beams. Local predicts pair probabilities, learning both to reach a document through a posting and to keep it when trimming the candidate pool (pp. 4–5, 22–24). Direct encodes a query without generation. The codes can be shared even when indexes differ. Appendix D specifies adjacent pairings for Local and learned pairings for Global.

Table 7 (p. 27) contains the problem for the paper’s central pitch. On MS MARCO, Direct beats both generators on query-level Recall@10 and reciprocal rank. The question shifts from whether all three interfaces work to whether a generator earns its cost over the same codes.

## What the new controls buy

[vAVh](https://openreview.net/forum?id=TMJfwImQGZ&noteId=11tBMU07Yu) asks for a simpler binary competitor, matched cost and a reason to depart from dense retrieval. The [deployment comparison](https://openreview.net/forum?id=TMJfwImQGZ&noteId=pAmQ3r2ZEt) shows 11.19 versus 221 MiB of persistent retrieval state for compact Direct versus dense FP16. Median latency is similar at 35.37 versus 34.71 ms, while Recall@10 drops from 91.36 to 88.93. At equal binary state, [Direct beats BPR+EMA](https://openreview.net/forum?id=TMJfwImQGZ&noteId=Gdpxhi4ZSk) by 0.72 points from unrounded data, with paired interval 0.44–1.01. The [fixed-feature control](https://openreview.net/forum?id=TMJfwImQGZ&noteId=S1LGorPRni) also favors learned BSI, though OPQ fits unlabeled vectors.

[dA3W](https://openreview.net/forum?id=TMJfwImQGZ&noteId=0QsuY7pvpC) asks whether other representations can support the interfaces and when each is useful. [Adapted baselines](https://openreview.net/forum?id=TMJfwImQGZ&noteId=80ZmMsiYrp) and [released generators](https://openreview.net/forum?id=TMJfwImQGZ&noteId=M2Lxru4OT0) help separate access from ranking, though candidate counts differ. [Removing both regularizers](https://openreview.net/forum?id=TMJfwImQGZ&noteId=EjoEJqeP1I) barely changes asymmetric Recall@10. With identical adjacent postings and 4,096 addresses, [Local beats Global](https://openreview.net/forum?id=TMJfwImQGZ&noteId=tDijswRvCc) 90.20 to 88.66. Using local pairs from Global’s own beams also beats requiring complete matches.

[weYe](https://openreview.net/forum?id=TMJfwImQGZ&noteId=HKmSeXSDvB) flags calibration queries, target-selected BEIR policies and dense additions in NQ. The [official-corpus response](https://openreview.net/forum?id=TMJfwImQGZ&noteId=j6OZ8BnqI3) reports native Local/Global 89.87/87.85. A separate [canonical-corpus comparison](https://openreview.net/forum?id=TMJfwImQGZ&noteId=H5E6uSil6l) fixes cosine scoring and disables dense insertion. Dense, Direct, Local and Global score 91.09, 91.03, 90.20 and 89.49. Earlier development touched the holdout and BEIR targets. The [resource ledger](https://openreview.net/forum?id=TMJfwImQGZ&noteId=qENWLP1xG4) confirms that the MS hybrid’s 1.984 GiB index uses another 134.982 GiB of cached vectors (Table 15, p. 31). The compact Direct setup above omits this cache. The [reviewer](https://openreview.net/forum?id=TMJfwImQGZ&noteId=pAjwpLkVTi) maintains the rating.

## What survives

The [authors](https://openreview.net/forum?id=TMJfwImQGZ&noteId=eXWsep7StG) show Local improves from 90.28 to 90.57 with fixed postings. The [chair](https://openreview.net/forum?id=TMJfwImQGZ&noteId=5KFcQ0Jys5) still sees no persuasive reason to generate addresses given Direct’s matched quality advantage and recommends [rejection](https://openreview.net/forum?id=TMJfwImQGZ&noteId=HtKztikqGs). Compare equally funded query-only adaptation for both. Then count which relevant documents Local uniquely reaches and what a routing rule can recover on new queries. An improvement over a model’s own prior version leaves the simpler model’s headroom unknown.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [vAVh](https://openreview.net/forum?id=TMJfwImQGZ&noteId=11tBMU07Yu) | 60 | substantive | Identifies a simpler binary alternative and asks when it beats dense retrieval after matching cost. No independent timing. |
| [dA3W](https://openreview.net/forum?id=TMJfwImQGZ&noteId=0QsuY7pvpC) | 60 | substantive | Questions whether the proposed interfaces require the new representation and requests adapted controls. |
| [weYe](https://openreview.net/forum?id=TMJfwImQGZ&noteId=HKmSeXSDvB) | 70 | substantive | Checks target-dependent policy selection and dense additions and revisits generalization after the official-corpus response. |

<!-- checked pages=1-31 reviews=all discussion=all -->
