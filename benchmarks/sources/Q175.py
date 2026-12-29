# Q175  RelayCaching: Accelerating LLM Collaboration via Decoding KV Cache Reuse

table(7, "Table 1", [
    {"protocol":"2 agents, greedy"},
    {"protocol":"3 agents, greedy"},
    {"protocol":"4 agents, greedy"},
    {"protocol":"4 agents, stochastic mean±std over three seeds"},
], [
    ({"method":"Full"}, "85.97 84.69 84.69 84.26±0.31"),
    ({"method":"Zero"}, "40.33 40.03 53.68 45.94±1.51"),
    ({"method":"CacheBlend"}, "76.72 77.56 74.73 72.81±1.01"),
    ({"method":"EPIC"}, "58.73 66.46 58.42 55.68±0.70"),
    ({"method":"KVCOMM"}, "84.23 82.34 84.91 82.89±0.56"),
    ({"method":"RelayCaching"}, "84.84 85.50 85.17 85.04±0.31"),
],
    benchmark="GSM8K",
    metric="Accuracy",
    direction="higher",
    unit="%",
    model="Llama-3.1-8B-Instruct")

table(7, "Table 1", [
    {"protocol":"2 agents, greedy"},
    {"protocol":"3 agents, greedy"},
    {"protocol":"4 agents, greedy"},
    {"protocol":"4 agents, stochastic mean±std over three seeds"},
], [
    ({"method":"Full"}, "71.24 73.20 66.67 68.95±0.46"),
    ({"method":"Zero"}, "67.97 41.18 35.29 33.55±2.00"),
    ({"method":"CacheBlend"}, "69.28 64.71 66.67 55.34±0.34"),
    ({"method":"EPIC"}, "69.28 45.10 43.79 39.00±1.00"),
    ({"method":"KVCOMM"}, "68.63 69.28 66.01 64.71±2.36"),
    ({"method":"RelayCaching"}, "69.28 71.90 67.97 64.71±0.66"),
],
    benchmark="MMLU",
    metric="Accuracy",
    direction="higher",
    unit="%",
    model="Llama-3.1-8B-Instruct")

table(7, "Table 1", [
    {"protocol":"2 agents, greedy"},
    {"protocol":"3 agents, greedy"},
    {"protocol":"4 agents, greedy"},
    {"protocol":"4 agents, stochastic mean±std over three seeds"},
], [
    ({"method":"Full"}, "82.61 85.71 87.58 82.78±0.69"),
    ({"method":"Zero"}, "81.99 85.09 86.96 80.30±0.44"),
    ({"method":"CacheBlend"}, "82.61 84.47 85.71 81.49±0.88"),
    ({"method":"EPIC"}, "81.99 83.23 86.34 80.43±1.20"),
    ({"method":"KVCOMM"}, "82.61 83.23 85.09 78.57±0.44"),
    ({"method":"RelayCaching"}, "82.61 85.09 87.58 82.82±0.29"),
],
    benchmark="HumanEval",
    metric="Pass@1",
    direction="higher",
    unit="%",
    model="Qwen2.5-Coder-7B-Instruct")

coverage("Table 1 includes every task, method, agent count and decoding setting. Timing, memory and ablations are excluded.")
