# QQQ · QQQ: Quality Quattuor-Bit Quantization for Large Language Models

[arXiv:2406.09904v3](https://arxiv.org/html/2406.09904v3) · Experiment setup, §4.3 and Fig. 6 discussion

**Reported evidence.** On A100 80 GB GPUs with vLLM continuous batching and paged attention, prompts have 1,024 tokens and completions 128. For Llama-2-13B, W4A8 QQQ reaches up to 2.24× FP16 throughput and 1.25× GPTQ via Marlin. The W4A16 baselines run similarly at small batches and diverge at larger batches. These maxima can occur at different batch sizes.

**Control to run.** Compare W4A8 and W4A16 at a fixed batch and request arrival trace. Also measure numerical loss from activation quantization.

**Scope remaining.** Exact per-point values, simultaneous maxima, serving tail latency and execution.
