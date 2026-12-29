# QSpar: Co-Designing Sparse Attention and Quantized Weights for Long-Context Self-Speculative Decoding
common = dict(benchmark="RULER", hardware="NVIDIA A100 80GB", model="Qwen3-8B", direction="higher", unit="×", evaluator="vLLM", group_size="128")
table(7, "Section 5.2, Figure 4a discussion", [dict(metric="maximum end-to-end speedup vs AR")], [
    (dict(method="QSpar + AWQ"), "2.21"),
], protocol="128K batch × context budget, 8K–128K context", **common)
table(7, "Section 5.2, Figure 4b discussion", [dict(metric="approximate drafter-side speedup")], [
    (dict(method="QSpar + MagicDec-Stream"), "2.14"),
    (dict(method="QSpar + MagicDec-Quest"), "1.45"),
    (dict(method="QSpar + Vegas"), "2.12"),
], protocol="64K context, batch 2, AWQ", **common)
table(8, "Section 5.2, Figure 5 discussion", [dict(benchmark="AIME25", prompt="Thinking enabled"), dict(benchmark="RULER")], [
    (dict(model="Qwen3-4B"), "1.39 1.34"),
    (dict(model="Qwen3-14B"), "2.20 1.93"),
    (dict(model="Qwen3-32B", hardware="Two NVIDIA GPUs via NVLink, tensor parallelism"), "1.73 1.66"),
], method="QSpar + AWQ", protocol="Batch 1", metric="decode speedup vs Vegas", **common)
table(8, "Section 5.2, Figure 5 discussion", [
    dict(model="DeepSeek-R1-Distill-Llama-8B", benchmark="AIME25", prompt="Thinking enabled"),
    dict(model="Meta-Llama-3.1-8B-Instruct", benchmark="RULER"),
], [(dict(method="QSpar + AWQ"), "1.82 1.62")], protocol="Batch 1", metric="decode speedup vs Vegas", **common)
coverage("Inline speedups in §5.2. No bar heights estimated. Figure-only throughput, approximate acceptance ranges and appendix excluded.")
