# COMET · COMET: Towards Practical W4A4KV4 LLMs Serving

[arXiv:2410.12168v1](https://arxiv.org/html/2410.12168v1) · Figs. 11–12 throughput protocols

**Reported evidence.** On one A100 80 GB SXM4, the maximum-throughput test reports mean 2.02× and 1.63× over TensorRT-LLM W4A16 for 1,024/512 and 128/128 input/output lengths. A separate Llama-3-8B test at equal batch sizes and 1,024/512 reports 1.37× over the best TensorRT-LLM configurations. Both tests use the same 80 GB device. The allowed batch sizes, model panel and baseline selection change.

**Control to run.** Measure a fixed model first at equal batch and then at each memory limit, retaining identical output lengths.

**Scope remaining.** Effective KV rate, per-point latency, swapping behavior and complete reproduction.
