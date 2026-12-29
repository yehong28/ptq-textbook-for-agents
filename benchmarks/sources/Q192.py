# Q192  LFQ: Logit-aware Final-block Quantization for Boosting the Generation Quality of Low-Bit Quantized LLMs

table(5, "Table 1", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"IFEval","metric":"Accuracy","unit":"%","direction":"higher","protocol":"greedy"},
    {"benchmark":"MATH500","metric":"Accuracy","unit":"%","direction":"higher","protocol":"greedy"},
], [
    ({"model":"Qwen2.5-7B-Instruct","method":"BF16"}, "6.85 73.49 70.79 74.2"),
    ({"model":"Qwen2.5-7B-Instruct","method":"FlexRound","weight_bits":"4"}, "7.23 72.50 69.50 72.6"),
    ({"model":"Qwen2.5-7B-Instruct","method":"FlexRound+LFQ (Ours)","weight_bits":"4"}, "7.21 72.48 71.35 73.4"),
    ({"model":"Qwen2.5-7B-Instruct","method":"FlexRound","weight_bits":"3","group_size":"128"}, "7.63 70.13 66.54 65.6"),
    ({"model":"Qwen2.5-7B-Instruct","method":"FlexRound+LFQ (Ours)","weight_bits":"3","group_size":"128"}, "7.58 70.26 67.84 68.0"),
    ({"model":"Qwen2.5-7B-Instruct","method":"OmniQuant","weight_bits":"4"}, "7.73 71.00 68.21 69.8"),
    ({"model":"Qwen2.5-7B-Instruct","method":"OmniQuant+LFQ (Ours)","weight_bits":"4"}, "7.53 70.99 69.50 71.6"),
    ({"model":"Qwen2.5-7B-Instruct","method":"OmniQuant","weight_bits":"3","group_size":"128"}, "8.08 68.43 68.21 63.6"),
    ({"model":"Qwen2.5-7B-Instruct","method":"OmniQuant+LFQ (Ours)","weight_bits":"3","group_size":"128"}, "7.91 68.39 68.58 64.4"),
    ({"model":"Qwen2.5-7B-Instruct","method":"Block-AP","weight_bits":"4"}, "7.87 69.60 66.73 68.0"),
    ({"model":"Qwen2.5-7B-Instruct","method":"Block-AP+LFQ (Ours)","weight_bits":"4"}, "7.77 69.94 68.02 69.0"),
    ({"model":"Qwen2.5-7B-Instruct","method":"Block-AP","weight_bits":"3","group_size":"128"}, "8.70 67.09 61.00 60.0"),
    ({"model":"Qwen2.5-7B-Instruct","method":"Block-AP+LFQ (Ours)","weight_bits":"3","group_size":"128"}, "8.18 67.06 63.77 61.8"),
    ({"model":"Qwen2.5-14B-Instruct","method":"BF16"}, "5.24 78.82 79.85 78.4"),
    ({"model":"Qwen2.5-14B-Instruct","method":"FlexRound","weight_bits":"4"}, "5.67 77.33 77.82 76.4"),
    ({"model":"Qwen2.5-14B-Instruct","method":"FlexRound+LFQ (Ours)","weight_bits":"4"}, "5.62 77.31 78.00 77.2"),
    ({"model":"Qwen2.5-14B-Instruct","method":"FlexRound","weight_bits":"3","group_size":"128"}, "6.15 75.84 75.05 69.6"),
    ({"model":"Qwen2.5-14B-Instruct","method":"FlexRound+LFQ (Ours)","weight_bits":"3","group_size":"128"}, "6.11 75.85 77.08 71.6"),
    ({"model":"Qwen2.5-14B-Instruct","method":"OmniQuant","weight_bits":"4"}, "5.93 76.64 73.94 73.4"),
    ({"model":"Qwen2.5-14B-Instruct","method":"OmniQuant+LFQ (Ours)","weight_bits":"4"}, "5.89 76.66 75.23 75.2"),
    ({"model":"Qwen2.5-14B-Instruct","method":"OmniQuant","weight_bits":"3","group_size":"128"}, "6.43 75.62 74.31 70.4"),
    ({"model":"Qwen2.5-14B-Instruct","method":"OmniQuant+LFQ (Ours)","weight_bits":"3","group_size":"128"}, "6.36 75.73 75.42 69.8"),
    ({"model":"Qwen2.5-14B-Instruct","method":"Block-AP","weight_bits":"4"}, "6.23 76.84 70.79 71.6"),
    ({"model":"Qwen2.5-14B-Instruct","method":"Block-AP+LFQ (Ours)","weight_bits":"4"}, "6.17 76.86 72.27 72.4"),
    ({"model":"Qwen2.5-14B-Instruct","method":"Block-AP","weight_bits":"3","group_size":"128"}, "6.81 74.58 71.72 67.0"),
    ({"model":"Qwen2.5-14B-Instruct","method":"Block-AP+LFQ (Ours)","weight_bits":"3","group_size":"128"}, "6.69 74.58 72.46 68.0"),
])

table(6, "Table 2", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MATH500","metric":"Accuracy","unit":"%","direction":"higher","protocol":"avg@8"},
    {"benchmark":"AIME′24","metric":"Accuracy","unit":"%","direction":"higher","protocol":"greedy"},
    {"benchmark":"AIME′24","metric":"Accuracy","unit":"%","direction":"higher","protocol":"pass@8"},
], [
    ({"model":"L1-Max-Qwen-7B","method":"BF16"}, "29.57 54.58 89.05±0.74 46.67 55.30"),
    ({"model":"L1-Max-Qwen-7B","method":"FlexRound","weight_bits":"4"}, "31.20 53.43 87.45±0.75 30.00 51.71"),
    ({"model":"L1-Max-Qwen-7B","method":"FlexRound+LFQ (Ours)","weight_bits":"4"}, "30.44 53.10 88.40±0.86 43.33 55.09"),
    ({"model":"L1-Max-Qwen-7B","method":"FlexRound","weight_bits":"3","group_size":"128"}, "31.45 52.24 85.35±0.64 23.33 41.85"),
    ({"model":"L1-Max-Qwen-7B","method":"FlexRound+LFQ (Ours)","weight_bits":"3","group_size":"128"}, "29.46 52.53 86.50±0.54 30.00 45.18"),
    ({"model":"DeepSeek-R1-Distill-Llama-8B","method":"BF16"}, "11.85 55.69 72.53±1.16 30.00 30.49"),
    ({"model":"DeepSeek-R1-Distill-Llama-8B","method":"FlexRound","weight_bits":"4"}, "12.61 54.57 70.10±1.37 16.67 27.71"),
    ({"model":"DeepSeek-R1-Distill-Llama-8B","method":"FlexRound+LFQ (Ours)","weight_bits":"4"}, "12.46 54.21 71.95±1.20 26.67 30.07"),
    ({"model":"DeepSeek-R1-Distill-Llama-8B","method":"FlexRound","weight_bits":"3","group_size":"128"}, "13.80 53.61 67.00±0.97 10.00 15.98"),
    ({"model":"DeepSeek-R1-Distill-Llama-8B","method":"FlexRound+LFQ (Ours)","weight_bits":"3","group_size":"128"}, "13.24 54.03 69.25±0.85 13.33 16.97"),
])

table(6, "Table 3", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"IFEval","metric":"Accuracy","unit":"%","direction":"higher","protocol":"greedy"},
    {"benchmark":"AIME′25","metric":"Accuracy","unit":"%","direction":"higher","protocol":"greedy"},
    {"benchmark":"AIME′25","metric":"Accuracy","unit":"%","direction":"higher","protocol":"pass@1"},
], [
    ({"model":"Qwen3-30B-A3B-Instruct-2507","method":"BF16"}, "7.00 81.12 83.18 66.67 62.50"),
    ({"model":"Qwen3-30B-A3B-Instruct-2507","method":"GPTQ","weight_bits":"4","group_size":"128"}, "7.32 80.15 82.26 50.00 55.63"),
    ({"model":"Qwen3-30B-A3B-Instruct-2507","method":"FlexRound","weight_bits":"4","group_size":"128"}, "7.33 80.24 82.44 53.33 57.29"),
    ({"model":"Qwen3-30B-A3B-Instruct-2507","method":"FlexRound+LFQ (Ours)","weight_bits":"4","group_size":"128"}, "7.27 80.25 82.99 60.00 58.75"),
])

table(8, "Table 5", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"IFEval","metric":"Accuracy","unit":"%","direction":"higher","protocol":"greedy"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher","protocol":"greedy"},
], [
    ({"model":"Llama 3.1 8B Instruct","method":"BF16"}, "6.75 68.34 74.49 84.99"),
    ({"model":"Llama 3.1 8B Instruct","method":"FlexRound","weight_bits":"4"}, "7.06 66.19 70.24 81.35"),
    ({"model":"Llama 3.1 8B Instruct","method":"FlexRound+RILQ","weight_bits":"4"}, "6.95 66.86 71.90 80.52"),
    ({"model":"Llama 3.1 8B Instruct","method":"FlexRound+LFQ","weight_bits":"4"}, "7.06 66.97 72.09 81.80"),
    ({"model":"Llama 3.1 8B Instruct","method":"OmniQuant","weight_bits":"4"}, "7.49 64.87 70.61 78.17"),
    ({"model":"Llama 3.1 8B Instruct","method":"OmniQuant+RILQ","weight_bits":"4"}, "7.24 66.07 71.35 78.85"),
    ({"model":"Llama 3.1 8B Instruct","method":"OmniQuant+LFQ","weight_bits":"4"}, "7.47 65.48 71.35 79.76"),
    ({"model":"Llama 3.1 8B Instruct","method":"Block-AP","weight_bits":"4"}, "7.76 63.24 68.58 73.84"),
    ({"model":"Llama 3.1 8B Instruct","method":"Block-AP+RILQ","weight_bits":"4"}, "7.43 64.62 68.58 73.92"),
    ({"model":"Llama 3.1 8B Instruct","method":"Block-AP+LFQ","weight_bits":"4"}, "7.69 63.77 68.76 74.45"),
])

table(7, "Table 4", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"IFEval","metric":"Accuracy","unit":"%","direction":"higher","protocol":"greedy"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher","protocol":"greedy"},
], [
    ({"method":"Reference (N/A)"}, "6.75 68.34 74.49 84.99"),
    ({"method":"FlexRound","weight_bits":"4","format":"Per-channel"}, "7.06 66.19 70.24 81.35"),
    ({"method":"FlexRound+LFQ","notes":"LM head only","weight_bits":"4","format":"Per-channel"}, "7.08 66.75 71.53 81.58"),
    ({"method":"FlexRound+LFQ","notes":"LM head and cross-entropy","weight_bits":"4","format":"Per-channel"}, "7.06 66.97 72.09 81.80"),
    ({"method":"OmniQuant","weight_bits":"4","format":"Per-channel"}, "7.49 64.87 70.61 78.17"),
    ({"method":"OmniQuant+LFQ","notes":"LM head only","weight_bits":"4","format":"Per-channel"}, "7.48 64.77 71.35 78.32"),
    ({"method":"OmniQuant+LFQ","notes":"LM head and cross-entropy","weight_bits":"4","format":"Per-channel"}, "7.47 65.48 71.35 79.76"),
    ({"method":"Block-AP","weight_bits":"4","format":"Per-channel"}, "7.76 63.24 68.58 73.84"),
    ({"method":"Block-AP+LFQ","notes":"LM head only","weight_bits":"4","format":"Per-channel"}, "7.74 63.54 68.39 74.00"),
    ({"method":"Block-AP+LFQ","notes":"LM head and cross-entropy","weight_bits":"4","format":"Per-channel"}, "7.69 63.77 68.76 74.45"),
],
    model="Llama 3.1 8B Instruct")

coverage("Tables 1–5 include all models, decoding variants, head and loss ablations and RILQ comparisons. Appendix results are excluded.")
