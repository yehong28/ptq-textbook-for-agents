# ULMoE: Algorithm-System Co-design for Efficient Ultra-Low-Bit MoE Compression and Serving
tasks = [dict(benchmark=x, shots="5" if x in ("MMLU","GSM8K") else None)
         for x in ["MMLU","GSM8K","HumanEval","IFEval","AIME24","AIME25","MATH500","GPQA","LiveCodeBench-v6","Avg"]]
table(8, "Table 1", tasks, [
    (dict(model="Qwen3-30B-2507", method="BF16"), "81.04 86.13 93.29 91.13 85.00 81.67 97.80 71.97 62.71 83.42"),
    (dict(model="Qwen3-30B-2507", method="AWQ", weight_bits="2"), "77.67 84.38 86.59 87.77 63.33 56.67 95.90 62.88 53.14 74.26"),
    (dict(model="Qwen3-30B-2507", method="GEMQ", weight_bits="2"), "73.71 78.32 85.37 90.05 40.00 36.67 92.00 42.93 32.00 63.45"),
    (dict(model="Qwen3-30B-2507", method="ULMoE", weight_bits="2"), "80.15 85.29 89.63 90.41 80.00 78.33 96.90 68.06 60.43 81.02"),
    (dict(model="Qwen3.5-35B", method="BF16"), "83.40 90.60 95.12 92.45 91.67 90.00 98.60 84.09 73.00 88.77"),
    (dict(model="Qwen3.5-35B", method="AWQ", weight_bits="2"), "80.39 86.96 90.24 89.45 80.00 71.67 97.40 78.03 50.29 80.49"),
    (dict(model="Qwen3.5-35B", method="GEMQ", weight_bits="2"), "80.37 88.78 85.98 88.85 46.67 43.33 91.70 76.67 31.43 70.42"),
    (dict(model="Qwen3.5-35B", method="ULMoE", weight_bits="2"), "82.34 89.84 93.29 91.61 89.17 85.84 98.80 82.07 68.57 86.84"),
    (dict(model="Qwen3.6-35B", method="BF16"), "84.52 88.55 96.95 91.49 90.00 90.83 98.90 84.22 75.72 89.02"),
    (dict(model="Qwen3.6-35B", method="AWQ", weight_bits="2"), "81.23 88.93 90.24 89.57 81.67 73.33 97.30 77.02 64.00 82.59"),
    (dict(model="Qwen3.6-35B", method="GEMQ", weight_bits="2"), "81.06 88.78 82.93 88.85 60.00 40.00 85.60 71.21 33.71 70.24"),
    (dict(model="Qwen3.6-35B", method="ULMoE", weight_bits="2"), "84.00 89.76 95.12 90.65 90.83 85.84 99.00 82.32 73.71 87.91"),
    (dict(model="GLM4.7-Flash", method="BF16"), "73.50 86.28 85.98 87.17 76.67 65.00 97.10 71.21 46.29 76.58"),
    (dict(model="GLM4.7-Flash", method="AWQ", weight_bits="2"), "64.39 67.25 70.73 73.26 41.67 36.67 87.40 50.76 32.57 58.30"),
    (dict(model="GLM4.7-Flash", method="GEMQ", weight_bits="2"), "56.07 53.22 61.59 70.24 16.67 26.67 78.20 42.93 14.86 46.72"),
    (dict(model="GLM4.7-Flash", method="ULMoE", weight_bits="2"), "69.88 81.96 75.00 84.05 77.50 63.33 95.60 64.90 45.72 73.10"),
    (dict(model="Gemma4-26B", method="BF16"), "83.86 87.72 95.12 93.76 90.00 87.50 99.00 80.31 75.86 88.13"),
    (dict(model="Gemma4-26B", method="AWQ", weight_bits="2"), "77.76 82.64 93.29 92.57 73.33 61.67 97.40 70.20 57.71 78.51"),
    (dict(model="Gemma4-26B", method="GEMQ", weight_bits="2"), "81.17 86.81 90.85 92.93 43.33 56.67 90.40 68.18 22.29 70.29"),
    (dict(model="Gemma4-26B", method="ULMoE", weight_bits="2"), "81.74 87.64 95.12 93.88 87.50 81.67 98.50 76.64 74.57 86.36"),
    (dict(model="Qwen3.5-122B", method="BF16"), "87.12 88.86 92.68 93.88 91.67 90.00 99.20 86.36 75.29 89.45"),
    (dict(model="Qwen3.5-122B", method="AWQ", weight_bits="2"), "85.52 85.06 89.63 92.69 76.67 75.00 98.10 84.34 69.14 84.02"),
    (dict(model="Qwen3.5-122B", method="GEMQ", weight_bits="2"), "84.20 82.34 89.02 91.21 60.00 71.67 94.50 61.11 33.71 74.20"),
    (dict(model="Qwen3.5-122B", method="ULMoE", weight_bits="2"), "86.22 89.46 93.90 93.29 89.17 87.50 99.40 86.11 72.14 88.58"),
    (dict(model="GLM4.5-Air", method="BF16"), "81.65 84.69 87.20 89.69 87.50 80.83 98.00 68.18 60.71 82.05"),
    (dict(model="GLM4.5-Air", method="AWQ", weight_bits="2"), "79.21 87.11 56.10 81.18 80.00 66.67 92.00 59.09 22.29 69.29"),
    (dict(model="GLM4.5-Air", method="GEMQ", weight_bits="2"), "77.43 86.13 50.61 80.87 70.00 63.33 89.20 56.57 6.86 64.56"),
    (dict(model="GLM4.5-Air", method="ULMoE", weight_bits="2"), "80.36 87.79 87.20 89.33 82.50 79.17 97.15 67.43 60.14 81.23"),
], metric="accuracy", direction="higher", notes="Two-bit budget applies to routed experts.")
table(9, "Table 2", tasks[4:], [
    (dict(method="FP4"), "95.00 98.34 98.80 91.67 93.14 95.39"),
    (dict(method="ULMoE", weight_bits="2"), "95.00 98.34 98.40 91.41 92.00 95.03"),
], model="DeepSeek-V4-Flash-0731", metric="accuracy", direction="higher", protocol="Max reasoning effort")
table(9, "Table 3", [dict(benchmark=x) for x in ["GSM8K","MBPP","HumanEval","MATH500","Avg"]], [
    (dict(method="BF16", model="LLaDA2.0-mini"), "92.04 67.20 84.76 76.20 80.05"),
    (dict(method="ULMoE", model="LLaDA2.0-mini"), "91.66 65.20 81.10 77.20 78.79"),
    (dict(method="BF16", model="DiffusionGemma"), "96.44 67.20 89.02 77.60 82.57"),
    (dict(method="ULMoE", model="DiffusionGemma"), "96.21 66.40 90.24 74.60 81.86"),
], metric="accuracy", direction="higher")
coverage("Tables 1–3 on downstream accuracy. Serving figures excluded.")
