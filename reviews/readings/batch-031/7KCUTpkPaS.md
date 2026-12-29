# CipherGenome: Homomorphic Inference for Genomic Mixture-of-Experts
Coverage | Paper: archived extracted text pp. 1–19 of 19 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 1 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=7KCUTpkPaS) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=7KCUTpkPaS&noteId=6qkpAxLHY2)

## What is being preserved

The intended client has private inputs and limited accelerator memory. [Sections 3–4, pp. 3–5](https://openreview.net/pdf?id=7KCUTpkPaS#page=3) place the public linear expert projections of a 15.1B MoE on external servers while the client keeps attention, routing, embeddings and nonlinearities. The servers are assumed to follow the protocol. The paper distinguishes confidentiality of inputs from visibility of routing metadata and excludes malicious output corruption. The speedup uses reusable input-independent data stored on the client. This reading evaluates the reported numerical and systems evidence only.

Three different fidelity comparisons matter.

1. [Table 4, p. 16](https://openreview.net/pdf?id=7KCUTpkPaS#page=16) checks integer kernel agreement against reference computations. An exact kernel can still sit inside an approximate model.
2. [Table 5, p. 16](https://openreview.net/pdf?id=7KCUTpkPaS#page=16) uses the original fp32 model as the KL reference. With a bf16 backbone, the encrypted arm's excess over exact local experts is 2.54 × 10⁻⁴ nats/token on 72 windows, with upper confidence limit 3.95 × 10⁻⁴ below the 5 × 10⁻⁴ margin. Plain int16 already adds 1.95 × 10⁻⁴ against the same comparator. Calling the entire excess an encryption effect includes quantization. Replaying fp32 routes reduces both arms' total KL to about 0.0004. This is strong evidence for path dependence. It does not isolate the layer responsible for each changed route.
3. [Tables 9–10, p. 18](https://openreview.net/pdf?id=7KCUTpkPaS#page=18) compare encrypted inference to the *same quantized* plaintext experts. For example, int4 AWQ+GPTQ gives 99.81% top-1 agreement at the reported operating point. This says how faithfully the system runs that quantized model. Measuring its degradation from the original checkpoint requires another reference.

## Why the deployment claim remained open

- [wtEu](https://openreview.net/forum?id=7KCUTpkPaS&noteId=jYf175GqTj) accepts the numerical controls and converts hint-mode traffic of 8.94 MB/token into about 9.15 GB per 1,024-token window across 48 dependent client/server exchanges. [Appendix C, p. 15](https://openreview.net/pdf?id=7KCUTpkPaS#page=15) places both GPUs on the same host. The requested test separates client and server time and compares realistic link speeds and latency with local execution including storage offload. The [follow-up](https://openreview.net/forum?id=7KCUTpkPaS&noteId=Yma1MopoPS) keeps the rating over the deployment premise.
- [ryAc](https://openreview.net/forum?id=7KCUTpkPaS&noteId=XhWXQCTmUp) cross-checks the 23 GB reusable hint against the client's 80 GB GPU, the 6.3 GiB measured peak and roughly 30 GB of bf16 weights. Hint storage location and a matched local timing are missing. The reviewer also requests consistent security accounting, a comparable GPU baseline and clarity about visible metadata under padding. [Tables 7–9, pp. 17–18](https://openreview.net/pdf?id=7KCUTpkPaS#page=17) support the central objection. The 4.59 MB/token traffic result, 8.9% identification rate and 5.03 s latency belong to different configurations. Even the same coarse padding yields 23.3% identification for longer windows against 6.25% chance. The paper gives no end-to-end timing for full padding.
- [LEtv](https://openreview.net/forum?id=7KCUTpkPaS&noteId=8EBXdp6CBD) independently asks when the client could not run the model locally, notes prior open-weight linear outsourcing in [§2, p. 3](https://openreview.net/pdf?id=7KCUTpkPaS#page=3), and questions transfer from one model and public bacterial references to human data. The CPU estimate versus batched H100 timing in [Fig. 3, p. 7](https://openreview.net/pdf?id=7KCUTpkPaS#page=7) combines hardware, workload and method differences. The reviewer also finds the overview too dense.

The [chair](https://openreview.net/forum?id=7KCUTpkPaS&noteId=qGfUA90hxh) mentions author responses, but none survives here. The decision rests on the missing local and realistic-network comparisons and inconsistent evidence across configurations. [Page 9](https://openreview.net/pdf?id=7KCUTpkPaS#page=9) discloses author AI assistance with writing and synthetic benchmark scripts.

## Transfer to PTQ

Report a row for each deployable configuration with quality against original and matched quantized references, live versus replayed routing, resident memory, offline bytes, online bytes and measured latency. A row pairing the best numbers from separate ablations would describe a system nobody ran.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [wtEu](https://openreview.net/forum?id=7KCUTpkPaS&noteId=jYf175GqTj) | 60 | substantive | Derives total traffic and serial communication from model depth and per-token bytes, then asks for a crossover against local offloading. The follow-up adds no measurements. |
| [ryAc](https://openreview.net/forum?id=7KCUTpkPaS&noteId=XhWXQCTmUp) | 70 | substantive | Reconciles distinct tables and specifies which outcomes would move the recommendation. No local timing or combined run verifies the proposed comparison. |
| [LEtv](https://openreview.net/forum?id=7KCUTpkPaS&noteId=8EBXdp6CBD) | 60 | substantive | Compares reusable storage with weight size and points to related linear outsourcing. CPU practicality is a hypothesis without measured latency. |

<!-- checked pages=1-19 reviews=all discussion=all -->
