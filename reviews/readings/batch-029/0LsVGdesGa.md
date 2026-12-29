# Recent KV Cache Optimization Strategies for Efficient Large Language Model Inference

Coverage | Paper: pp. 1–17 of 17 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=0LsVGdesGa#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=0LsVGdesGa) · [Chair](https://openreview.net/forum?id=0LsVGdesGa&noteId=ybARvwwEzn) · [Reject](https://openreview.net/forum?id=0LsVGdesGa&noteId=6YkcT9Bxsq)

## When an accounting discrepancy changes a decision

The authors aim to guide deployment across quantization, eviction, architecture and memory management. Seventeen reports supply nine sets of published-table observations, one public benchmark with numerical logs and seven contextual sources. Of 433 published observations, 377 survive exclusions and just 28 meet a metadata-completeness rule (§§3.2–3.3 and 4.1, pp. 3–5). The strongest result comes from auditing that single benchmark.

For group size 32, an FP16 scale and minimum add one bit per scalar. Four-bit payloads therefore require at least 5/16 of FP16 storage before counting uncompressed residuals. The authors infer prompt length from baseline bytes, then use it to predict the quantized tensor bytes. The logged document length omits 45–218 prompt tokens, enough to move 20 of 1,200 instances across length buckets. Corrected accounting agrees with all 4,800 recorded KIVI measurements. KIVI-4 occupies 31.26–32.19% of FP16 and always exceeds a 25% cache budget (Eq. 2, Fig. 1, pp. 4–6 and Appendix B, pp. 15–16).

On matched requests, the tested SnapKV setting uses less space and has higher cached-forward rates than KIVI-4, but uses more space than KIVI-2. These orderings hold at a 10% multiplicative margin in both runs. The rate excludes parts of generation and the logs lack realized output length. Three aggregation rules preserve the top method in all 45 cells while altering lower ranks twice (§§4.3–4.4, pp. 6–7). Changing which candidates qualify can remove KIVI from a separate GEAR frontier (Fig. 4, p. 8).

## How a useful audit outruns its evidence

[tYde](https://openreview.net/forum?id=0LsVGdesGa&noteId=p9rh0MQY2i) asks which recommendations have quality and systems measurements on identical configurations. Table 1 on p. 9 already identifies that gap. The broader recommendations below it still prescribe techniques for edge, batched and very long contexts. Appendix A counts exclusions among extracted rows but gives no complete search-to-inclusion tally for the literature.

[zEcB](https://openreview.net/forum?id=0LsVGdesGa&noteId=DakHUezBIT) asks how A100 results transfer across hardware and requests further serving artifacts. Matching devices within a study protects a local comparison. It supplies no validated transfer rule across devices. The reviewer’s question about the margin is partly answered by the four tested values and the 10% result.

[G7mm](https://openreview.net/forum?id=0LsVGdesGa&noteId=S1up5d0gBX) asks whether a formula derived from the same implementation independently validates anything. The check exposes a length-field error, but cannot establish a second implementation’s performance. The reviewer also identifies the jump from conditional prefix reuse to unconditional quality claims, missing architectural comparisons, and a reference to random-effects scripts on p. 10 without reported pooled estimates.

## What to retain

The [chair](https://openreview.net/forum?id=0LsVGdesGa&noteId=ybARvwwEzn) recommends [rejection](https://openreview.net/forum?id=0LsVGdesGa&noteId=6YkcT9Bxsq) on scope and measurement grounds. No response is archived. The defensible discovery is an exclusion rule. Under an explicit storage cap, accounting alone can rule out a configuration. Selecting a replacement still requires co-measured quality, peak memory and complete-request performance.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [tYde](https://openreview.net/forum?id=0LsVGdesGa&noteId=p9rh0MQY2i) | 60 | substantive | Connects the missing simultaneous measurements to individual deployment claims. Several requests for clearer qualifications overlap with limitations already stated. |
| [zEcB](https://openreview.net/forum?id=0LsVGdesGa&noteId=DakHUezBIT) | 50 | mixed | Identifies the unvalidated hardware mapping but misses the margin sweep. Lack of new theory carries little weight for the accounting result. |
| [G7mm](https://openreview.net/forum?id=0LsVGdesGa&noteId=S1up5d0gBX) | 70 | substantive | Compares conditional claims with final recommendations and asks what exact agreement can validate. Mention of scripts alone cannot establish what analysis ran. The manuscript discloses AI-assisted formatting on p. 10. |

<!-- checked pages=1-17 reviews=all discussion=all -->
