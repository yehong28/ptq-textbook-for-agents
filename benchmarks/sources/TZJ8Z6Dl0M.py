# ICLR | TZJ8Z6Dl0M

table(
    7, "Table 1",
    [
        {"metric": "Accuracy","direction": "higher","unit": "%","benchmark": "MMLU-Pro"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "BF16","model": "Llama-3.1-8B","format": "BF16 weights"}, "36.26 7.937"),
        ({"method": "Quantar","model": "Llama-3.1-8B","format": "BF16 weights"}, "35.85 7.982"),
        ({"method": "BF16","model": "Mistral-Nemo-12B","format": "BF16 weights"}, "38.94 7.679"),
        ({"method": "Quantar","model": "Mistral-Nemo-12B","format": "BF16 weights"}, "38.84 7.746"),
        ({"method": "BF16","model": "Qwen3-32B","format": "BF16 weights"}, "70.39 10.210"),
        ({"method": "Quantar","model": "Qwen3-32B","format": "BF16 weights"}, "70.00 10.249"),
        ({"method": "BF16","model": "Nemotron-3-Ultra","format": "BF16 weights"}, "81.59 3.746"),
        ({"method": "Quantar","model": "Nemotron-3-Ultra","format": "BF16 weights"}, "81.45 3.748"),
        ({"method": "BF16","model": "DeepSeek-V3.1","format": "NVFP4 weights"}, "78.25 4.185"),
        ({"method": "Quantar","model": "DeepSeek-V3.1","format": "NVFP4 weights"}, "77.98 4.193"),
    ],

)

table(
    7, "Table 2",
    [
        {"benchmark": "MMLU-STEM","metric": "Accuracy","direction": "higher","unit": "%","shots": "0"},
        {"benchmark": "HellaSwag","metric": "Accuracy","direction": "higher","unit": "%","shots": "0"},
        {"benchmark": "ARC-e","metric": "Accuracy","direction": "higher","unit": "%","shots": "0"},
        {"benchmark": "ARC-c","metric": "Accuracy","direction": "higher","unit": "%","shots": "0"},
        {"benchmark": "BoolQ","metric": "Accuracy","direction": "higher","unit": "%","shots": "0"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher","unit": "%","shots": "0"},
        {"benchmark": "WinoGrande-XL","metric": "Accuracy","direction": "higher","unit": "%","shots": "0"},
        {"benchmark": "LAMBADA OpenAI","metric": "Accuracy","direction": "higher","unit": "%","shots": "0"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher","unit": "%","shots": "0"},
        {"benchmark": "WikiText-2","metric": "Word perplexity","direction": "lower"},
    ],
    [
        ({"model": "DeepSeek-V3.1","method": "BF16"}, "85.4 68.0 86.7 64.7 88.3 83.2 79.8 16.9 71.6 4.19"),
        ({"model": "DeepSeek-V3.1","method": "Quantar"}, "85.6 67.9 87.1 64.0 88.3 83.5 79.3 16.8 71.6 4.19"),
        ({"model": "Qwen3-32B","method": "BF16"}, "82.4 63.9 84.4 57.8 86.1 80.8 73.2 26.6 69.4 10.21"),
        ({"model": "Qwen3-32B","method": "Quantar"}, "82.5 64.1 84.1 58.4 85.6 80.8 72.5 26.6 69.3 10.25"),
        ({"model": "Llama-3.1-8B","method": "BF16"}, "54.7 60.0 81.4 51.2 82.5 80.1 74.2 19.3 62.9 7.94"),
        ({"model": "Llama-3.1-8B","method": "Quantar"}, "54.6 60.0 81.6 52.0 82.0 79.7 73.8 19.4 62.9 7.98"),
    ],

)

table(
    8, "Table 4",
    [
        {"benchmark": "LongBench-E Single-doc QA","metric": "Score"},
        {"benchmark": "LongBench-E Multi-doc QA","metric": "Score"},
        {"benchmark": "LongBench-E Few-shot","metric": "Score"},
        {"benchmark": "LongBench-E Code","metric": "Score"},
        {"benchmark": "LongBench-E Avg.","metric": "Score"},
        {"benchmark": "GSM8K-CoT","shots": "8","metric": "Strict match"},
    ],
    [
        ({"method": "BF16"}, "12.4 9.2 39.9 33.5 25.6 87.3"),
        ({"method": "Quantar"}, "13.1 9.7 41.2 35.1 26.6 87.8"),
    ],
    model="DeepSeek-V3.1",
    direction="higher",
    unit="×100",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 7), Table 4 (p. 8). The precision of the weights is distinguished from communication. Changes relative to BF16, RULER, transfer and latency remain untranscribed. Other tables, figures and appendix results remain outside this extraction.")
