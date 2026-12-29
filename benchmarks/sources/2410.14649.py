# arXiv | 2410.14649

table(
    7, "Table 2",
    [
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Task Avg.","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "Dense","model": "Mistral-7B-v0.3"}, "4.82 7.72 68.7"),
        ({"method": "Uniform","model": "Mistral-7B-v0.3","protocol": "70% average sparsity"}, "23.08 30.03 49.9"),
        ({"method": "OWL","model": "Mistral-7B-v0.3","protocol": "70% average sparsity"}, "17.22 21.66 51.9"),
        ({"method": "EvoPress","model": "Mistral-7B-v0.3","protocol": "70% average sparsity"}, "14.42 16.46 53.8"),
        ({"method": "Dense","model": "Llama-3-8B"}, "5.54 7.10 68.6"),
        ({"method": "Uniform","model": "Llama-3-8B","protocol": "70% average sparsity"}, "85.84 98.35 44.1"),
        ({"method": "OWL","model": "Llama-3-8B","protocol": "70% average sparsity"}, "48.07 52.32 48.4"),
        ({"method": "EvoPress","model": "Llama-3-8B","protocol": "70% average sparsity"}, "28.76 33.72 50.8"),
        ({"method": "Dense","model": "Phi-3-Medium-14B"}, "4.02 8.31 73.2"),
        ({"method": "Uniform","model": "Phi-3-Medium-14B","protocol": "70% average sparsity"}, "16.66 24.73 56.5"),
        ({"method": "OWL","model": "Phi-3-Medium-14B","protocol": "70% average sparsity"}, "15.66 23.38 55.4"),
        ({"method": "EvoPress","model": "Phi-3-Medium-14B","protocol": "70% average sparsity"}, "13.83 19.13 59.8"),
    ],

)

table(
    8, "Table 3",
    [
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Task Avg.","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "Dense","model": "Mistral-7B-v0.3"}, "4.82 7.72 68.7"),
        ({"method": "Uniform","model": "Mistral-7B-v0.3","protocol": "GPTQ, 3-bit budget","group_size": "128","weight_bits": "3"}, "5.54 8.57 66.3"),
        ({"method": "DP","model": "Mistral-7B-v0.3","protocol": "GPTQ, 3-bit budget","group_size": "128","effective_bits": "3","mixed_precision": "Layer-wise"}, "5.79 8.84 66.0"),
        ({"method": "EvoPress","model": "Mistral-7B-v0.3","protocol": "GPTQ, 3-bit budget","group_size": "128","effective_bits": "3","mixed_precision": "Layer-wise"}, "5.21 8.42 67.1"),
        ({"method": "Dense","model": "Llama-3-8B"}, "5.54 7.10 68.6"),
        ({"method": "Uniform","model": "Llama-3-8B","protocol": "GPTQ, 3-bit budget","group_size": "128","weight_bits": "3"}, "12.19 15.76 60.2"),
        ({"method": "DP","model": "Llama-3-8B","protocol": "GPTQ, 3-bit budget","group_size": "128","effective_bits": "3","mixed_precision": "Layer-wise"}, "29.00 20.03 61.3"),
        ({"method": "EvoPress","model": "Llama-3-8B","protocol": "GPTQ, 3-bit budget","group_size": "128","effective_bits": "3","mixed_precision": "Layer-wise"}, "7.49 12.03 64.3"),
        ({"method": "Dense","model": "Phi-3-Medium-14B"}, "4.02 8.31 73.2"),
        ({"method": "Uniform","model": "Phi-3-Medium-14B","protocol": "GPTQ, 3-bit budget","group_size": "128","weight_bits": "3"}, "5.18 9.05 70.0"),
        ({"method": "DP","model": "Phi-3-Medium-14B","protocol": "GPTQ, 3-bit budget","group_size": "128","effective_bits": "3","mixed_precision": "Layer-wise"}, "5.72 9.71 69.1"),
        ({"method": "EvoPress","model": "Phi-3-Medium-14B","protocol": "GPTQ, 3-bit budget","group_size": "128","effective_bits": "3","mixed_precision": "Layer-wise"}, "5.09 9.00 70.8"),
    ],

)

coverage("Extracted Table 2 (p. 7), Table 3 (p. 8). Table 2 reports pruning and Table 3 reports weight quantization. The budget for nonuniform profiles is an average. The depth pruning example and curves are excluded. Other tables, figures and appendix results remain outside this extraction.")
