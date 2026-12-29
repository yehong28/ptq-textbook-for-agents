# arXiv | 2510.19482

table(
    5, "Table 1",
    [
        {"model": "LLaMA2-7B"},
        {"model": "LLaMA2-13B"},
        {"model": "LLaMA3.1-8B"},
        {"model": "LLaMA3.1-70B"},
    ],
    [
        ({"method": "Baseline","weight_bits": "16","effective_bits": "16"}, "6.97 6.47 8.89 6.92"),
        ({"method": "GPTQ","weight_bits": "2","group_size": "128","effective_bits": "2.25"}, "33.70 20.97 181.82 22.76"),
        ({"method": "OmniQuant","weight_bits": "2","group_size": "128","effective_bits": "2.25"}, "15.02 11.05 31.76 21.79"),
        ({"method": "ApiQ","weight_bits": "2","group_size": "128","effective_bits": "2.25"}, "12.04 9.72 22.19 -"),
        ({"method": "PB-LLM*","effective_bits": "2.2"}, "20.60 15.32 57.33 34.52"),
        ({"method": "ShiftAddLLM","weight_bits": "2","group_size": "128","effective_bits": "2.37"}, "14.60 9.85 21.97 18.16"),
        ({"method": "AnyBCQ","weight_bits": "2","group_size": "128","effective_bits": "2.37"}, "12.17 9.85 21.64 14.15"),
        ({"method": "ELUTQ","weight_bits": "2","group_size": "128","effective_bits": "2.37"}, "11.21 9.43 15.08 10.65"),
        ({"method": "DB-LLM","weight_bits": "2","group_size": "64"}, "9.62 8.38 18.74 12.87"),
        ({"method": "ELUTQ","weight_bits": "2","group_size": "64","effective_bits": "2.75"}, "9.12 8.02 14.43 10.21"),
        ({"method": "GPTQ","weight_bits": "3","group_size": "128","effective_bits": "3.25"}, "7.89 7.00 11.66 8.18"),
        ({"method": "AWQ","weight_bits": "3","group_size": "128","effective_bits": "3.25"}, "7.84 6.94 11.58 8.32"),
        ({"method": "OmniQ","weight_bits": "3","group_size": "128","effective_bits": "3.25"}, "7.75 6.98 11.66 8.12"),
        ({"method": "GANQ","weight_bits": "3","effective_bits": "3.25"}, "7.51 6.80 10.95 -"),
        ({"method": "ShiftAddLLM","weight_bits": "3","group_size": "128","effective_bits": "3.50"}, "7.70 6.92 11.14 7.78"),
        ({"method": "AnyBCQ","weight_bits": "3","group_size": "128","effective_bits": "3.50"}, "7.55 6.84 12.23 7.62"),
        ({"method": "ELUTQ","weight_bits": "3","group_size": "128","effective_bits": "3.50"}, "7.45 6.77 10.47 7.42"),
    ],
    benchmark="C4",
    metric="Perplexity",
    direction="lower",
    protocol="Context length 2048",
)

table(
    5, "Table 2",
    [
        {"model": "LLaMA3.1-8B"},
        {"model": "LLaMA3.1-70B"},
        {"model": "Qwen3-8B"},
        {"model": "Qwen3-14B"},
        {"model": "Qwen3-32B"},
    ],
    [
        ({"method": "FP16","weight_bits": "16"}, "69.25 75.52 68.10 71.29 72.15"),
        ({"method": "GPTQ","weight_bits": "3","group_size": "128"}, "64.21 71.28 63.04 67.28 66.44"),
        ({"method": "AWQ","weight_bits": "3","group_size": "128"}, "64.98 72.13 59.65 62.31 67.10"),
        ({"method": "OmniQ","weight_bits": "3","group_size": "128"}, "64.46 71.55 62.76 64.35 66.89"),
        ({"method": "ELUTQ","weight_bits": "3","group_size": "128"}, "65.62 73.13 66.41 70.03 70.21"),
        ({"method": "GPTQ","weight_bits": "2","group_size": "128"}, "35.98 45.57 39.45 48.96 50.34"),
        ({"method": "OminQ","weight_bits": "2","group_size": "128"}, "40.91 53.57 45.17 53.36 55.28"),
        ({"method": "PB-LLM*","weight_bits": "2.2"}, "30.51 41.46 35.18 41.67 43.79"),
        ({"method": "AnyBCQ","weight_bits": "2","group_size": "128"}, "55.21 65.38 58.32 61.74 63.81"),
        ({"method": "ELUTQ","weight_bits": "2","group_size": "128"}, "57.79 66.70 59.44 64.99 65.57"),
    ],
    benchmark="Five-task average",
    metric="Accuracy",
    direction="higher",
    unit="%",
    shots="0",
    evaluator="lm eval v0.4.9",
    protocol="Acc without normalization",
)

coverage("Extracted Table 1 (p. 5), Table 2 (p. 5). Table 1 reports BPW separately from weight bits. PB-LLM* uses GPTQ and 20% salient weights. The ablation and resource tables are excluded. Other tables, figures and appendix results remain outside this extraction.")
