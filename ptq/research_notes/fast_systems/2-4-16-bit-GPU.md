# 2/4/16-bit GPU · Fast and Efficient 2-bit LLM Inference on GPU: 2/4/16-bit in a Weight Matrix with Asynchronous Dequantization

[arXiv:2311.16442v4](https://arxiv.org/html/2311.16442v4) · Table 3, Llama-2-7B and 70B rows

**Reported evidence.** On one RTX 3090, Llama-2-7B reaches 45.2 tokens/s versus GPTQ 37.5 and PyTorch 25.9. Power entries rise from 290 W for PyTorch to 350 W for the proposed method. The 70B comparison uses two A100s for PyTorch and one for GPTQ and the proposed method. The reported 1.31× throughput gain there differs from 2.62× runtime cost reduction.

**Control to run.** Hold device count, power cap, context and output quality fixed. Compare joules per token alongside tokens/s.

**Scope remaining.** Power sampling method, effective packed rate and complete cost assumptions.
