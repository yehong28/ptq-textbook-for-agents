# ICLR | ShjsDbBcCq

table(
    7, "Table 2",
    [
        {"benchmark": "ARC-C","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "BoolQ","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "HellaSwag","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "WinoGrande","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "Original","weight_bits": "16","model": "Llama 3-3B","protocol": "Sparsity 0%"}, "46.2 78.5 70.5 62.3 75.4 67.3 66.7 11.05"),
        ({"method": "GPTQ (quant-only)","weight_bits": "3","model": "Llama 3-3B","protocol": "Sparsity 0%"}, "24.8 50.6 31.3 44.0 58.7 58.1 44.6 713.47"),
        ({"method": "SparseGPT+GPTQ","weight_bits": "4","model": "Llama 3-3B","protocol": "Sparsity 50%"}, "34.4 76.3 59.0 47.1 71.2 60.9 58.2 20.36"),
        ({"method": "GapSQ (Ours)","weight_bits": "4","model": "Llama 3-3B","protocol": "Sparsity 50%"}, "36.0 76.1 60.3 49.5 70.1 64.3 59.4 18.06"),
        ({"method": "SparseGPT+GPTQ","weight_bits": "3","model": "Llama 3-3B","protocol": "Sparsity 50%"}, "26.6 58.4 40.6 37.6 64.2 58.0 47.6 359.47"),
        ({"method": "GapSQ (Ours)","weight_bits": "3","model": "Llama 3-3B","protocol": "Sparsity 50%"}, "34.7 75.6 58.9 46.1 70.3 61.3 57.8 19.48"),
        ({"method": "Original","weight_bits": "16","model": "Llama 3-8B","protocol": "Sparsity 0%"}, "55.1 84.1 79.3 68.3 80.7 74.4 73.6 7.22"),
        ({"method": "GPTQ (quant-only)","weight_bits": "3","model": "Llama 3-8B","protocol": "Sparsity 0%"}, "47.4 77.3 73.7 50.7 75.6 67.6 65.4 28.97"),
        ({"method": "SparseGPT+GPTQ","weight_bits": "4","model": "Llama 3-8B","protocol": "Sparsity 50%"}, "45.2 79.2 71.1 53.5 76.9 69.8 66.0 12.24"),
        ({"method": "GapSQ (Ours)","weight_bits": "4","model": "Llama 3-8B","protocol": "Sparsity 50%"}, "47.2 78.6 72.0 56.0 77.0 71.6 67.1 10.58"),
        ({"method": "SparseGPT+GPTQ","weight_bits": "3","model": "Llama 3-8B","protocol": "Sparsity 50%"}, "35.4 63.8 65.4 46.4 69.3 63.0 57.2 30.52"),
        ({"method": "GapSQ (Ours)","weight_bits": "3","model": "Llama 3-8B","protocol": "Sparsity 50%"}, "39.2 75.2 69.7 50.4 71.8 68.8 62.5 11.72"),
        ({"method": "Original","weight_bits": "16","model": "Qwen 2.5-7B","protocol": "Sparsity 0%"}, "56.4 86.7 74.9 72.9 77.6 67.8 72.7 8.61"),
        ({"method": "GPTQ (quant-only)","weight_bits": "3","model": "Qwen 2.5-7B","protocol": "Sparsity 0%"}, "47.3 81.7 75.7 62.3 76.0 64.0 67.8 10.63"),
        ({"method": "SparseGPT+GPTQ","weight_bits": "4","model": "Qwen 2.5-7B","protocol": "Sparsity 50%"}, "48.1 83.4 72.7 62.4 76.8 69.5 68.8 10.85"),
        ({"method": "GapSQ (Ours)","weight_bits": "4","model": "Qwen 2.5-7B","protocol": "Sparsity 50%"}, "50.6 85.1 73.9 64.9 78.1 69.4 70.3 10.34"),
        ({"method": "SparseGPT+GPTQ","weight_bits": "3","model": "Qwen 2.5-7B","protocol": "Sparsity 50%"}, "44.4 78.9 69.9 59.9 76.4 65.6 65.8 12.69"),
        ({"method": "GapSQ (Ours)","weight_bits": "3","model": "Qwen 2.5-7B","protocol": "Sparsity 50%"}, "46.4 79.1 72.0 59.1 76.7 68.5 67.0 11.81"),
        ({"method": "Original","weight_bits": "16","model": "Qwen 2.5-72B","protocol": "Sparsity 0%"}, "62.7 89.1 86.1 83.4 83.5 77.7 80.4 3.88"),
        ({"method": "GPTQ (quant-only)","weight_bits": "3","model": "Qwen 2.5-72B","protocol": "Sparsity 0%"}, "61.3 89.5 85.7 81.3 82.5 74.0 79.0 6.44"),
        ({"method": "SparseGPT+GPTQ","weight_bits": "4","model": "Qwen 2.5-72B","protocol": "Sparsity 50%"}, "61.4 88.3 83.5 77.1 82.1 77.4 78.3 6.85"),
        ({"method": "GapSQ (Ours)","weight_bits": "4","model": "Qwen 2.5-72B","protocol": "Sparsity 50%"}, "61.6 90.1 85.4 80.0 83.0 77.0 79.5 5.91"),
        ({"method": "SparseGPT+GPTQ","weight_bits": "3","model": "Qwen 2.5-72B","protocol": "Sparsity 50%"}, "59.8 86.4 77.9 76.3 81.4 75.4 76.2 8.51"),
        ({"method": "GapSQ (Ours)","weight_bits": "3","model": "Qwen 2.5-72B","protocol": "Sparsity 50%"}, "60.5 90.5 84.7 79.1 82.6 76.1 78.9 7.37"),
    ],

)

coverage("Extracted Table 2 (p. 7). This captures original, quantization-only and sparse comparisons. Deltas, compression times and ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
