# SPARQ — A Subspace-Preserving Mixed Precision LMO Optimizer

Coverage | Paper: pp. 1–30 of 30 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=IVUGHkPXHT#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=IVUGHkPXHT) · [Chair](https://openreview.net/forum?id=IVUGHkPXHT&noteId=DNuNUezwtp) · [Reject](https://openreview.net/forum?id=IVUGHkPXHT&noteId=IDl3fX6BQQ)

## Quantize the state, then measure what the optimizer does to it

Scion computes a parameter update from a moving average of gradients. SPARQ applies a spectral linear minimization oracle to every matrix and an RMS rule to vectors. For matrices it tracks a low-rank subspace with one warm-started iteration, stores INT8 factors and an INT4 dense residual, and reconstructs them for the next step. Vector states stay FP32. The current direction is formed before storage (Algorithm 1, p. 4). The authors credit MuonGRASP for the compression recipe (pp. 14–16).

A controlled small-model experiment motivates measuring direction error. At group size 128, relative hidden-matrix error rises from 0.116 to 0.479 after the spectral operation while embedding error stays near 0.105 under the same routing (pp. 25, 27, Table 3). Treat the exact numbers cautiously. Figure 1 (p. 3) labels its seed-zero example group size 128 but gives hidden errors 0.1071 and 0.4527, inconsistent with Table 3’s tiny three-seed standard deviations if these refer to the same runs.

## What would establish the mechanism?

[Khjq](https://openreview.net/forum?id=IVUGHkPXHT&noteId=KV6zzrTaLM) separates two interventions. Holding uniform spectral routing fixed isolates storage within the modified optimizer. It cannot establish how changing input and output routing from Sign affected the result. The reviewer proposes testing both routing schemes across FP32, uniform INT4 and SPARQ, with comparable tuning. The memory reports also diverge. For the nominal default on LLaMA 124M, p. 29 describes Figure 9 twice, giving 23 and 67 MB. The rank ablation on p. 27 gives 0.53 GB. Table 4 calls 67 MB an estimate (p. 28).

[jNWx](https://openreview.net/forum?id=IVUGHkPXHT&noteId=D119tOWxR4) notes that a generic compression theorem cannot select a compressor. Given a uniform conditional second-moment bound q² on storage error, constant gradient weight α limits RMS drift to (1 − α)q/α relative to an uncompressed EMA of the same gradients (pp. 5–6, 18–19). This is a coupled reference. The sensitivity estimate also needs full rank and weakens near small singular values (pp. 7, 23–24). Full-precision Scion downstream results and larger-model peak memory and runtime are missing.

[4cJq](https://openreview.net/forum?id=IVUGHkPXHT&noteId=XaOKgxjeID) asks whether extra bytes explain the benefit and how the algorithm ensures the assumed bound. In Table 1 (p. 9) LLaMA 124M gains 1.7 points on average over uniform INT4. LAMBADA alone rises from 19.4 to 30.6, contributing 1.6 points to the seven-task average. The other six tasks together gain just 0.5 points before averaging. The reviewer also flags the repeated Figure 9 account and indirect assumptions of Proposition 4.4.

## Spend the same number of bytes

No response is archived. The [chair](https://openreview.net/forum?id=IVUGHkPXHT&noteId=DNuNUezwtp) cites inherited methods, unexplained storage error and confounded gains before [rejection](https://openreview.net/forum?id=IVUGHkPXHT&noteId=IDl3fX6BQQ). The useful result is that equal buffer errors can yield very different direction errors. Match actual state bytes, vary which subspace gets the extra precision, and measure direction error, task dispersion and full-step peak memory together. Table 4 gives uniform INT4 only 58 MB against SPARQ’s 67. Authors disclose AI proofreading and language editing (p. 10).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [Khjq](https://openreview.net/forum?id=IVUGHkPXHT&noteId=KV6zzrTaLM) | 70 | substantive | Proposes a routing-by-storage comparison and reconciles multiple conflicting memory reports as a problem. The requested factorial has no reported result. |
| [jNWx](https://openreview.net/forum?id=IVUGHkPXHT&noteId=D119tOWxR4) | 60 | substantive | Separates a representation-independent theorem from choosing a subspace codec and points to the missing reference. No equal-budget control is developed. |
| [4cJq](https://openreview.net/forum?id=IVUGHkPXHT&noteId=XaOKgxjeID) | 70 | substantive | Identifies the task driving the average and the larger memory allocation, then checks the assumed error bound. The proposed explanation still requires an equal-byte trial. |

<!-- checked pages=1-30 reviews=all discussion=all -->
