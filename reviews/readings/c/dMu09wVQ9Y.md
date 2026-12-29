# BitLift: Unified Mixed-Precision Quantization and Caching for Efficient MoE Inference
Coverage | Paper: extracted text pp. 1–28 of 28, including appendices. Figure images excluded | Reviews: 3/3 | Discussion: all archived notes including 11 author responses, 2 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=dMu09wVQ9Y) · ICLR 2027 · [Accepted](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=nS6E5yz2DS)

## The decision hiding in the cache

A batch-one MoE decoder can choose how much of each expert to fetch. It can also choose how much of an expert already in memory to use. BitLift separates those two choices. The aim in [§§1–3](https://openreview.net/pdf?id=dMu09wVQ9Y#page=3) is quality under a flash traffic constraint, even though expert weights still take four bits plus metadata on storage.

[Equations 4–10](https://openreview.net/pdf?id=dMu09wVQ9Y#page=4) build a two-bit affine base and two signed one-bit refinements. The grid ties their scales as 8τ, 2τ, τ and starts from an independent INT4 grid. A weighted mean of prefix errors drives GPTQ compensation of unprocessed columns using the damped input Gram matrix. [Appendices A–C](https://openreview.net/pdf?id=dMu09wVQ9Y#page=14) justify local updates given codes and a shared residual correction. They leave the discrete joint optimum open. [Figure 7](https://openreview.net/pdf?id=dMu09wVQ9Y#page=18) illustrates the bargain in one group of 128 weights. Normalized error increases from .150 to .166 for the two-bit prefix while three- and four-bit errors fall from .084 and .022 to .062 and .011.

[Equation 11](https://openreview.net/pdf?id=dMu09wVQ9Y#page=5) and [Appendix F](https://openreview.net/pdf?id=dMu09wVQ9Y#page=22) give the runtime distinction. BitLift-A uses a nominal precision per router rank. Qwen and OLMoE use 4,3,3,3,2,2,2,0 in the main schedule, so the nominal 2.375 bits count a skipped slot. BitLift-R also uses longer prefixes or revives skipped experts if those planes were resident before the token. These reads incur no extra fetch or recency update. Identical cache evolution follows for a fixed nominal trace. Actual outputs may change subsequent routing and traffic. The cache-dependent logit boost in Eq. 12 is a separate intervention.

## Evidence and its boundaries

[Table 1](https://openreview.net/pdf?id=dMu09wVQ9Y#page=6) gives Qwen-A 69.46 mean zero-shot accuracy at nominal 2.375 versus 69.71 for uniform Q3. [Table 2](https://openreview.net/pdf?id=dMu09wVQ9Y#page=8) holds the rank policy at 2.5 and obtains WikiText-2 perplexity 9.01 versus 9.33 using the D²MoE representation. The two-pool budget counts routed payload only. [Table 15](https://openreview.net/pdf?id=dMu09wVQ9Y#page=27) favors per-layer management at small capacities and global management at larger ones. At D = 48, topology alone saves roughly 1.5–1.6% on Qwen.

[Appendix E, Tables 5–6](https://openreview.net/pdf?id=dMu09wVQ9Y#page=20) turns measured traffic into analytical ceilings at 4 GB/s flash, 68 GB/s DRAM and 45 TOPS. Qwen-R at D = 128 executes 3.134 bits, with 64.83 MB/token from flash and 709.92 MB of resident reads. Its ceiling is 61.7 tokens/s versus A's 62.4. Only 2.4 ms/token of extra work can erase its serialized advantage over Q3. At D = 256, R saves roughly 63% flash traffic versus Q4 near Q4 quality. Executing 3.606 bits makes DRAM limiting at 83.3 tokens/s versus 100.1 for Q3 and 126.4 for A.

## How the reviews changed the claim

- [ktTF](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=WHn6xpL8B3) wanted a matched compensation test and comparison with the full D²MoE stack given the shared 2+1+1 construction. The [design reply](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=kEj8exTvcQ) reduces scale metadata from six to two bytes per group. The [compensation comparison](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=BMBkzkpUej) uses column-wise GPTQ for both, yet initialization, scale tying, sequential versus joint fitting and error aggregation all vary. The reported Mixtral five-task mean of 81.44 versus a published 79.86 for D²MoE-V1 at three bits cannot isolate a cause. The other controller was unavailable. After a [prompt](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=RFI4ornet2), [ktTF](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=FdTi4NBz8x) recognized practical value and retained a 2 on novelty. The [authors' defense](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=yKSA7XPmEI) emphasizes co-design.
- [MhwE](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=i51OS6SS2p) liked the cache contract but pressed on the tiny overhead margin, integrated baselines and policy selection. The [timing reply](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=puZGF8M1NK) performs real pinned transfers to an A100 with a rate floor on transfer time. Eight OLMoE windows, 64 input and 64 generated tokens, D = 48, gave 35.80 versus Q3's 42.15 ms/token at 4 GB/s and 65.13 versus 78.21 at 2 GB/s. Extra nonflash time at 4 GB/s was .14 ms versus Q3. The device and Qwen D = 128 question remains. [Validation matching](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=sjsJBBECpc) at D = 64 gives Qwen-R test perplexity 8.92 at 172.9 MB/token including metadata versus SliceMoE 9.10 at 246.3 and HOBBIT 9.06 at 427.8. The 1% matching rule applied on validation. The staged search included 18 schedules, 19 weight settings and five splits per budget, with calibration wall time unclear. After a [prompt](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=uR3e52VAe7), [MhwE](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=5ILjddaSIJ) acknowledged partial resolution, retaining the score. [Authors requested specifics](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=5333JrZydS).
- [1hn9](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=ohxsF7Hhf1) asked whether fixed ranks waste opportunities, how calibration shifts affect allocation, and about mixed baselines, first-token latency and throughput. A [BF16-guided oracle](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=9QyPBvN3LG) reallocating 2.5 bits across tokens and layers lowers Qwen WikiText/C4 perplexities from 9.0854/14.8174 to 8.9574/14.5723 in this experiment. Four calibration corpora span 1.06 accuracy points with policy fixed. [Additional baselines](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=idTPwUsOeJ) give Qwen means of 61.96 and 64.41 for MC-MoE and Chowdhury et al. versus 69.78 for A. A resident vLLM OLMoE test gives A 545.77 versus uniform INT3 475.17 tokens/s, excluding first-token time and flash caching. No further reviewer judgment follows the [reminder](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=wT4X6xZQDi).

The [chair](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=CeUecJAAcL) favored borderline acceptance despite three scores of 2, acknowledging implementation and batching limits.

## Textbook consequence

Keep the idea that an inference engine can spend cached precision independently of its fetch policy. Drop any claim that those bits are free to execute. Cross scale tying with the compensation rule at equal calibration budget. Then run A and R on the same recorded routes and on live generation, separately measuring metadata, DRAM reads and kernel time as capacity rises. The reversal at large capacity predicts exactly where maximizing resident precision should lose.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [ktTF](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=WHn6xpL8B3) | 70 | substantive | Matches the shared bit decomposition and asks for the complete competing treatment. The follow-up maintains the novelty concern. |
| [MhwE](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=i51OS6SS2p) | 70 | substantive | Focuses on the narrow overhead margin that can erase the cache benefit and revisits the actual timing. |
| [1hn9](https://openreview.net/forum?id=dMu09wVQ9Y&noteId=ohxsF7Hhf1) | 60 | substantive | Distinguishes the cost of fixed ranks from the effects of calibration shift and asks about first-token latency. |

<!-- checked pages=1-28 reviews=all discussion=all -->
