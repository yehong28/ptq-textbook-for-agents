# Q417  HiFC: High-efficiency Flash-based KV Cache Swapping for Scaling LLM Inference

table(7, "Table 3", [
    {"benchmark":"Qasper"},
    {"benchmark":"GovReport"},
    {"benchmark":"NarrativeQA"},
], [
    ({"method":"DRAM","model":"DS-Llama-8B"}, "302.0 172.0 95.1"),
    ({"method":"HiFC","model":"DS-Llama-8B"}, "301.3 182.3 95.8"),
    ({"method":"DRAM","model":"DS-Qwen-14B"}, "176.4 100.9 46.4"),
    ({"method":"HiFC","model":"DS-Qwen-14B"}, "175.3 103.5 46.6"),
    ({"method":"DRAM","model":"Mistral-7B"}, "281.0 163.0 416.1*"),
    ({"method":"HiFC","model":"Mistral-7B"}, "275.2 162.0 406.8*"),
],
    metric="Throughput",
    direction="higher",
    unit="tokens/s",
    protocol="KV swapping",
    notes="The two starred Mistral-7B results include requests truncated by the 32k context limit. Average lengths are 3.6k, 8.7k and 18.4k respectively.")

coverage("Table 3 includes both swap methods on three model–dataset grids. The comparison concerns KV swapping. Hardware costs, topology, storage and initialization tables are excluded.")
