# Q388 | QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs

table(
    8, "Table 1",
    [
        {"model": "LLAMA-2 7B"},
        {"model": "LLAMA-2 13B"},
        {"model": "LLAMA-2 70B"},
    ],
    [
        ({"method": "Baseline","protocol": "Weight quantization -, outlier features -, sequence length 2048"}, "5.47 4.88 3.32"),
        ({"method": "SmoothQuant","protocol": "Weight quantization RTN, outlier features 0, sequence length 2048"}, "83.12 35.88 -"),
        ({"method": "OmniQuant","protocol": "Weight quantization RTN, outlier features 0, sequence length 2048"}, "14.26 12.30 -"),
        ({"method": "QUIK-4B","protocol": "Weight quantization GPTQ, outlier features 256, sequence length 2048"}, "8.87 7.78 6.91"),
        ({"method": "QuaRot","weight_bits": "4","activation_bits": "4","kv_bits": "4","protocol": "Weight quantization GPTQ, outlier features 0, sequence length 2048"}, "6.10 5.40 3.79"),
        ({"method": "Atom-128G","group_size": "128","protocol": "Weight quantization GPTQ-128G, outlier features 128, sequence length 2048"}, "6.03 5.26 -"),
        ({"method": "QuaRot-128G","weight_bits": "4","activation_bits": "4","kv_bits": "4","group_size": "128","protocol": "Weight quantization GPTQ-128G, outlier features 0, sequence length 2048"}, "5.93 5.26 3.61"),
    ],
    metric="Perplexity",
    direction="lower",
    benchmark="WikiText-2",
)

table(
    8, "Table 2",
    [
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "WinoGrande","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "HellaSwag","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Arc-Easy","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Arc-Challenge","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "LAMBADA","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "FP16","model": "LLAMA2-7B"}, "79.11 69.06 75.99 74.58 46.25 73.90 69.82"),
        ({"method": "QuaRot","model": "LLAMA2-7B","weight_bits": "4","activation_bits": "4","kv_bits": "4"}, "76.77 63.77 72.16 69.87 40.87 70.39 65.64"),
        ({"method": "FP16","model": "LLAMA2-13B"}, "80.47 72.22 79.39 77.48 49.23 76.75 72.59"),
        ({"method": "QuaRot","model": "LLAMA2-13B","weight_bits": "4","activation_bits": "4","kv_bits": "4"}, "78.89 70.24 76.37 72.98 46.59 73.67 69.79"),
        ({"method": "FP16","model": "LLAMA2-70B"}, "82.70 77.98 83.84 80.98 57.34 79.58 77.07"),
        ({"method": "QuaRot","model": "LLAMA2-70B","weight_bits": "4","activation_bits": "4","kv_bits": "4"}, "82.43 76.24 81.82 80.43 56.23 78.73 75.98"),
    ],

)

table(
    9, "Table 3",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "WinoGrande","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "HellaSwag","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Arc-Easy","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Arc-Challenge","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "LAMBADA","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"model": "LLAMA-2 7B","method": "Baseline","format": "FP16"}, "5.47 79.11 69.06 75.99 74.58 46.25 73.90 69.82"),
        ({"model": "LLAMA-2 7B","method": "QuaRot-RTN","format": "INT4"}, "8.37 72.09 60.69 65.40 58.88 35.24 57.27 58.26"),
        ({"model": "LLAMA-2 7B","method": "QuaRot-RTN","format": "INT8"}, "5.50 78.94 68.67 75.80 74.79 45.39 74.33 69.65"),
        ({"model": "LLAMA-2 70B","method": "Baseline","format": "FP16"}, "3.32 82.70 77.98 83.84 80.98 57.34 79.58 77.07"),
        ({"model": "LLAMA-2 70B","method": "QuaRot-RTN","format": "INT4"}, "4.14 80.69 75.14 79.63 77.57 51.71 77.02 73.63"),
        ({"model": "LLAMA-2 70B","method": "QuaRot-RTN","format": "INT8"}, "3.33 82.97 77.98 83.67 80.77 58.11 79.53 77.17"),
    ],

)

table(
    9, "Table 4",
    [
        {"model": "LLAMA-2 7B"},
        {"model": "LLAMA-2 13B"},
        {"model": "LLAMA-2 70B"},
    ],
    [
        ({"method": "Baseline"}, "5.47 4.88 3.32"),
        ({"method": "QuaRot","weight_bits": "4","activation_bits": "4","kv_bits": "4","protocol": "GPTQ, KV cache group size 128"}, "6.10 5.40 3.79"),
        ({"method": "QuaRot-256G","weight_bits": "4","activation_bits": "4","kv_bits": "4","protocol": "GPTQ, KV cache group size 128","group_size": "256"}, "5.98 5.28 3.63"),
        ({"method": "QuaRot-128G","weight_bits": "4","activation_bits": "4","kv_bits": "4","protocol": "GPTQ, KV cache group size 128","group_size": "128"}, "5.93 5.26 3.61"),
        ({"method": "QuaRot-64G","weight_bits": "4","activation_bits": "4","kv_bits": "4","protocol": "GPTQ, KV cache group size 128","group_size": "64"}, "5.88 5.25 3.58"),
    ],
    metric="Perplexity",
    direction="lower",
    benchmark="WikiText-2",
)

coverage("Extracted Table 1 (p. 8), Table 2 (p. 8), Table 3 (p. 9), Table 4 (p. 9). Group size in Table 4 refers to the method label. The KV cache group stays at 128. Other tables, figures and appendix results remain outside this extraction.")
