# QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks

[Primary paper, 2402.04396v2](https://arxiv.org/html/2402.04396v2). Empirical reading of §§6.1–6.4, Tables 2, 4 and 6, Appendix D Algorithm 5, Table 10 header and Appendix F.

## How much of the gain needs fine-tuning?

[Table 4 and §6.4](https://arxiv.org/html/2402.04396v2#S6) give a useful staged comparison. For Llama 2 7B, nominal 2 bits and 4,096-token WikiText2 evaluation, the Hadamard variant without E8 or tuning scores 11.2 perplexity. Adding E8P gives 8.22 and tuning gives 6.19. FP16 is 5.12. At 4 bits the corresponding three scores are 5.29, 5.22 and 5.19.

[Algorithm 5](https://arxiv.org/html/2402.04396v2#A4) fits block outputs as layers are quantized, freezes each compressed weight matrix, then fits full-model logits using the remaining scale vectors, normalizations and head. Appendix F specifies 6,144 native-length RedPajama sequences for Hessians and 256 training plus 128 validation sequences for tuning.

## Compute and comparison limits

Appendix F.7 reports Llama 2 70B costs below 10 A100 GPU-hours without tuning and approximately 100 with tuning. Both exclude Hessian generation. Table 6’s 106.3 versus 33.1 tokens/s compares 2-bit with FP16 on Llama 2 7B, Hugging Face, RTX 4090.

The 2,048-token protocol gives 6.66 for that tuned 7B model (Table 2). Compare [TesseraQ](TesseraQ.md) against this number only after matching context, stored bytes, calibration source and recovery compute. The 0.47 shift induced by evaluation context here exceeds the apparent 0.16 gap to TesseraQ’s 6.82.

## Follow-up

At 2 and 4 bits, budget block tuning and end-to-end tuning separately, then compare marginal validation gains per GPU-hour. Replicate the no-tuning arm with the same Hessian samples. If the benefit disappears after fixing that sample budget, the claimed gain from recovery needs a narrower interpretation.

**Remaining checks** — Theory, remaining tables, visual plots and independent execution. Hessian-generation cost is missing from the quoted hours.
