# Replay the Curvature: Accurate and Scalable NVFP4 Quantization for Large Language Model Inference

[Primary paper, 2609.36654v1](https://arxiv.org/html/2609.36654v1). §4.1.4, §5, Appendices A and B excerpts, D.2–D.4 selections and D.6 stress-test description in HTML.

## The useful control

Each NVFP4 candidate scale starts from the same 16-weight group input. Local replay accounts for how earlier rounding affects later entries. The [factorial ablation, Appendix B Table 5](https://arxiv.org/html/2609.36654v1#A2), reports 11,968 Qwen3.5-397B-A17B correct answers. Replacing the conditional score with Euclidean scoring loses 90, removing replay loses 15 and removing both loses 115.

## A headline that depends on task weights

[Appendix D.4, Tables 8–9](https://arxiv.org/html/2609.36654v1#A4) gives Llama 3.3 70B Instruct W4A4 **100.84% recovery** relative to BF16. Its 9,468 versus 9,389 correct answers amount to 79 more. MMLU-Pro alone supplies 89 extra correct answers on 12,032 of 15,461 questions. The other six tasks together lose 10. The task-balanced average is 68.57 versus 68.58. The reported confidence interval against SOAR uses 80% for Llama and 95% for Qwen.

## Reproduction plan

§5.4 and Figure 3 separate measured W4A16 replay runs, 1.22 h on one GPU for 70B and 2.67 h on eight for 397B, from projected 397B GPTQ totals. Appendix D.2 distinguishes the 255-document accuracy protocol from 32 × 4,096 systems inputs. Appendix A describes planned releases.

Compare with [H-Scale](../../papers/H-Scale.md) using identical candidate scales and the same base reconstruction. Cross diagonal versus conditional scoring with static versus replayed residuals. Report both aggregation schemes and cost per layer. If the scoring change explains most of the benefit under both schemes, prioritize it on a constrained budget.

**Remaining checks** — Remaining appendices, raw traces, exact GPU SKU for end-to-end times and post-submission releases.
