# Training and inference of large language models using 8-bit floating point

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 4 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=AIbQ3HDDHU#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=AIbQ3HDDHU) · [Chair](https://openreview.net/forum?id=AIbQ3HDDHU&noteId=teI52TUuTm) · [Reject](https://openreview.net/forum?id=AIbQ3HDDHU&noteId=Y8LCdCOwsE)

## Is the gain due to different scales across tensors or across time?

The archive indexes this submission under *Training and inference*. The revised p. 1 says *Fine-tuning and inference*. The authors document power-of-two scaling based on each tensor's absolute maximum. Linear layers use FP8 E4 for weights and input activations and E5 for incoming gradients. Higher precision remains in accumulation, optimizer updates and dot-product attention (Figs. 1–3, pp. 2–4 and Appendix E). The three-bit margin described in §3.2 addresses overflow in backward accumulation, beyond the operand range calculation in Eq. 3. Appendix H.2 records software support on hardware without native FP8.

The comparisons vary two things at once. AMAX adapts separately for each tensor and microbatch. CSCALE fixes one exponent adjustment for every tensor throughout the run. Table 3 (p. 8) gives an MNLI inference interval of −3 to 2 for both 111M and 13B GPT. Table 6 (p. 9) shows fine-tuning shrinking from −3 to 2 at 111M to −1 to 0 at 13B. Some seeds fail even inside the larger model's interval. These are tolerances for reaching 99.5% of reference accuracy. Table 2 averages only the successful constant settings. Also, §4.4 shortens the constant-scale sweep for the two largest models to one epoch while Table 5 reports three for AMAX.

## When documentation becomes a research question

[ViM8](https://openreview.net/forum?id=AIbQ3HDDHU&noteId=ai1U0R8GVC) prizes the pseudocode and asks for transparent scope and attention results. The [authors](https://openreview.net/forum?id=AIbQ3HDDHU&noteId=0wnN3dGRce) defer both pretraining and extending the quantization to further layers. [ViM8 retains support](https://openreview.net/forum?id=AIbQ3HDDHU&noteId=AvaTV6agiO) while warning that conceptual applicability may fail experimentally. The 70B result is inference on Llama 2, including 69.3 versus 69.6 FP16 on MMLU (Table 4). Actual fine-tuning stops at 13B GPT.

[PWj7](https://openreview.net/forum?id=AIbQ3HDDHU&noteId=pOYj4I8JUT) identifies earlier exponent scaling work and asks for alternative statistics and formats. The [reply](https://openreview.net/forum?id=AIbQ3HDDHU&noteId=o1Sd53G75c) emphasizes simplicity, large-scale validation and Appendix C's discussion. [PWj7 increases to 5](https://openreview.net/forum?id=AIbQ3HDDHU&noteId=HFM0OIvfNP) while retaining the novelty objection. [LXwv](https://openreview.net/forum?id=AIbQ3HDDHU&noteId=fTsIIDpUjN) contrasts earlier FP8 studies, pretraining and the absence of speed measurements. The [response](https://openreview.net/forum?id=AIbQ3HDDHU&noteId=UbtHfZjpCw) distinguishes availability of implementation details. [LXwv](https://openreview.net/forum?id=AIbQ3HDDHU&noteId=BZVCrokdQj) asks which differing detail actually changes the result. The [revised scope](https://openreview.net/forum?id=AIbQ3HDDHU&noteId=6ftYLFhrwo) leaves the [chair](https://openreview.net/forum?id=AIbQ3HDDHU&noteId=teI52TUuTm) unconvinced about novelty and transfer from pretrained initializations.

Appendix I, p. 23 suggests a less expensive discriminating test. Weight and activation scales change little over time while gradient scales fluctuate more. Freeze per-tensor scales after a short warm-up, restore dynamic gradients alone, then restore full AMAX. Compare convergence across identical seeds and epochs and measure reduction traffic. This would reveal when computing fresh maxima earns its cost.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [ViM8](https://openreview.net/forum?id=AIbQ3HDDHU&noteId=ai1U0R8GVC) | 60 | substantive | Identifies the training ambiguity and singles out the actionable pseudocode. Retains a positive score without evidence for other layers. |
| [PWj7](https://openreview.net/forum?id=AIbQ3HDDHU&noteId=pOYj4I8JUT) | 60 | mixed | Offers specific scaling precedents but conflates per-tensor and per-parameter scaling and overstates experimental scope. |
| [LXwv](https://openreview.net/forum?id=AIbQ3HDDHU&noteId=fTsIIDpUjN) | 70 | substantive | After the title change, isolates the need to test implementation differences against preceding work. Full-scale pretraining remains only one possible test. |

<!-- checked pages=1-23 reviews=all discussion=all -->
