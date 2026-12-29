# Pushing the Limits of Large Language Model Quantization via the Linearity Theorem

[Primary paper, 2411.17525v1](https://arxiv.org/html/2411.17525v1). §§3.2–3.3, coefficient estimation and dynamic allocation in §5, §§6–8, Tables 4 and 6, selected method configurations in Appendix H.1.

## Which error predicts perplexity?

[Theorem 1 and §6.1](https://arxiv.org/html/2411.17525v1#S3) approximate expected perplexity increase with a sum of squared relative weight errors, each weighted by its layer. This assumes small perturbations, local smoothness and approximate isotropy within scaled curvature blocks. The authors allow unbiased compression in place of local optimality. Their Llama 3.1 8B comparison reports divergence at lower precision and closer agreement above 3 bits.

[Table 4](https://arxiv.org/html/2411.17525v1#S6), Llama 3.1 8B at 3.25 average bits, lists WikiText2 validation perplexity and five-shot MMLU.

| Method | Perplexity ↓ | MMLU % ↑ |
|---|---:|---:|
| GPTQ | 7.133 | 58.37 |
| Dynamic HIGGS using random tokens | 6.388 | 61.62 |
| Dynamic HIGGS using text | 6.359 | 61.37 |

§5’s data-free route still evaluates KL divergence on 287,000 random tokens. Appendix H.1 uses group 1,024 for HIGGS and 64 for GPTQ at this rate. Table 6 measures FLUTE on an RTX 4090. At batch 1 and 3 bits, the Hadamard path gives 150 versus 154 tokens/s.

## Proposed test

The [DRQ](DRQ.md) metric concerns activation-weighted reconstruction error. HIGGS starts from relative weight error. To test where they disagree, save matched-rate candidates from each quantizer on the same checkpoint. Rank by both proxies and compare with held-out perplexity and task accuracy at 2, 3 and 4 bits. If ranking quality breaks only below 3 bits, the problem may be the size of the perturbation. A method-specific failure at all rates would challenge transfer of the per-layer weights.

**Remaining checks** — Formal proofs, Figure 1 pixels, other appendix tables and end-to-end allocation runtime.
