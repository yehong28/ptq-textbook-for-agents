# Q407  KVCOMM: Online Cross-context KV-cache Communication for Efficient LLM-based Multi-agent Systems

table(8, "Table 1", [
    {"protocol":"2 agents"},
    {"protocol":"3 agents"},
    {"protocol":"4 agents"},
    {"protocol":"5 agents"},
], [
    ({"method":"Original"}, "47.1 66.7 68.0 69.9"),
    ({"method":"CacheBlend"}, "65.4 65.4 65.4 67.3"),
    ({"method":"KVCOMM"}, "64.7 68.6 68.0 69.9"),
],
    model="Llama-3.1-8B-Instruct",
    benchmark="MMLU",
    unit="%",
    metric="Accuracy",
    direction="higher")

table(8, "Table 1", [
    {"protocol":"2 agents"},
    {"protocol":"3 agents"},
    {"protocol":"4 agents"},
    {"protocol":"5 agents"},
], [
    ({"method":"Original"}, "0 0 0 0"),
    ({"method":"CacheBlend"}, "80 80 80 80"),
    ({"method":"KVCOMM"}, "74.5 69.9 70.1 67.6"),
],
    model="Llama-3.1-8B-Instruct",
    benchmark="MMLU",
    unit="%",
    metric="Reuse rate",
    notes="CacheBlend reports the fraction of tokens reusing caches. KVCOMM reports how often agents reuse all caches during serving.")

table(8, "Table 1", [
    {"protocol":"2 agents"},
    {"protocol":"3 agents"},
    {"protocol":"4 agents"},
    {"protocol":"5 agents"},
], [
    ({"method":"Original"}, "81.1 82.4 82.1 81.7"),
    ({"method":"CacheBlend"}, "82.0 75.1 65.1 57.1"),
    ({"method":"KVCOMM"}, "81.5 81.7 80.6 79.6"),
],
    model="Llama-3.1-8B-Instruct",
    benchmark="GSM8K",
    unit="%",
    metric="Accuracy",
    direction="higher")

table(8, "Table 1", [
    {"protocol":"2 agents"},
    {"protocol":"3 agents"},
    {"protocol":"4 agents"},
    {"protocol":"5 agents"},
], [
    ({"method":"Original"}, "0 0 0 0"),
    ({"method":"CacheBlend"}, "80 80 80 80"),
    ({"method":"KVCOMM"}, "79.6 77.0 73.4 71.0"),
],
    model="Llama-3.1-8B-Instruct",
    benchmark="GSM8K",
    unit="%",
    metric="Reuse rate",
    notes="CacheBlend reports the fraction of tokens reusing caches. KVCOMM reports how often agents reuse all caches during serving.")

table(8, "Table 1", [
    {"protocol":"2 agents"},
    {"protocol":"3 agents"},
    {"protocol":"4 agents"},
    {"protocol":"5 agents"},
], [
    ({"method":"Original"}, "86.3 83.9 84.5 85.1"),
    ({"method":"CacheBlend"}, "31.1 21.1 30.4 32.9"),
    ({"method":"KVCOMM"}, "81.4 83.2 83.2 83.2"),
],
    model="Qwen-2.5-coder-7B",
    benchmark="HumanEval",
    unit="%",
    metric="Pass@1",
    direction="higher")

table(8, "Table 1", [
    {"protocol":"2 agents"},
    {"protocol":"3 agents"},
    {"protocol":"4 agents"},
    {"protocol":"5 agents"},
], [
    ({"method":"Original"}, "0 0 0 0"),
    ({"method":"CacheBlend"}, "80 80 80 80"),
    ({"method":"KVCOMM"}, "87.6 84.7 81.1 77.8"),
],
    model="Qwen-2.5-coder-7B",
    benchmark="HumanEval",
    unit="%",
    metric="Reuse rate",
    notes="CacheBlend reports the fraction of tokens reusing caches. KVCOMM reports how often agents reuse all caches during serving.")

table(9, "Table 3", [
    {"prompt":"64 tokens"},
    {"prompt":"128 tokens"},
    {"prompt":"256 tokens"},
    {"prompt":"512 tokens"},
    {"prompt":"1024 tokens"},
], [
    ({"protocol":"3 agents, output length 128"}, "2.24x 2.31x 2.56x 3.07x 4.45x"),
    ({"protocol":"3 agents, output length 256"}, "2.50x 2.51x 2.83x 3.44x 4.75x"),
    ({"protocol":"3 agents, output length 512"}, "3.05x 3.18x 3.49x 4.09x 5.34x"),
    ({"protocol":"3 agents, output length 1024"}, "4.40x 4.48x 4.75x 5.35x 6.72x"),
],
    benchmark="Multi-agent prefix sequence sweep",
    model="Llama-3.1",
    method="KVCOMM",
    metric="Mean TTFT speedup",
    direction="higher",
    hardware="NVIDIA H100")

table(10, "Table 4", [
    {"protocol":"Rand-1"},
    {"protocol":"Rand-2"},
    {"protocol":"Ascending"},
    {"protocol":"Descending"},
], [
    ({"method":"KVCOMM"}, "68.0 72.5 67.3 66.0"),
],
    benchmark="MMLU",
    model="Llama-3.1",
    metric="Accuracy",
    direction="higher",
    unit="%",
    notes="Four agents, baseline accuracy 68.0%.")

table(10, "Table 6", [
    {"protocol":"4 agents, V = 20, γ = 0"},
    {"protocol":"4 agents, V = 20, γ = 0.1"},
    {"protocol":"4 agents, V = 20, γ = 0.3"},
    {"protocol":"4 agents, V = 20, γ = 0.5"},
    {"protocol":"4 agents, V = 20, γ = 0.7"},
    {"protocol":"4 agents, V = 20, γ = 0.9"},
], [
    ({"metric":"Accuracy","direction":"higher"}, "82.1 83.1 80.6 80.0 78.9 78.8"),
    ({"metric":"Reuse rate"}, "N/A 34.3 73.4 94.9 97.5 98.2"),
],
    benchmark="GSM8K",
    model="Llama-3.1",
    method="KVCOMM",
    unit="%")

coverage("Tables 1, 3, 4 and 6 cover agent count, latency speedups, order and threshold sweeps. The per-agent decomposition and alignment step combinations are excluded.")
