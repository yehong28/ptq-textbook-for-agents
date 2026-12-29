# AlphaQ: Calibration-Free Bit Allocation for Mixture-of-Experts Quantization
ppl = dict(benchmark="WikiText2",metric="perplexity",direction="lower")
six = [ppl,dict(benchmark="Six tasks",metric="average accuracy",direction="higher",shots="0")]
table(9,"Table 1",[ppl]+[dict(benchmark=x, shots="0") for x in ["PIQA","ARC-e","ARC-c","HellaSwag","WinoG.","Avg."]],[
    (dict(model="Mixtral-8×7B", method="Original", effective_bits="16"), "3.84 83.57 83.67 59.30 84.03 76.24 77.36"),
    (dict(model="Mixtral-8×7B", method="Uniform", effective_bits="2.5"), "6.16 79.38 77.40 50.26 58.84 73.40 67.86"),
    (dict(model="Mixtral-8×7B", method="BSP", effective_bits="2.5"), "13.61 68.23 54.97 28.38 55.61 62.19 53.88"),
    (dict(model="Mixtral-8×7B", method="Hessian", effective_bits="2.5"), "5.41 80.21 76.38 51.20 67.05 72.97 69.56"),
    (dict(model="Mixtral-8×7B", method="AFG", effective_bits="2.5"), "– 74.32 69.20 37.57 67.88 63.80 62.55"),
    (dict(model="Mixtral-8×7B", method="PMQ", effective_bits="2.5"), "5.32 80.36 77.10 51.28 69.23 73.95 70.38"),
    (dict(model="Mixtral-8×7B", method="AlphaQ", effective_bits="2.5"), "5.17 80.84 78.87 51.59 69.24 73.24 70.76"),
    (dict(model="Mixtral-8×7B", method="Uniform", effective_bits="3.5"), "4.29 81.28 83.04 54.95 73.58 76.19 73.81"),
    (dict(model="Mixtral-8×7B", method="PMQ", effective_bits="3.5"), "4.25 81.21 82.49 53.92 72.90 76.09 73.32"),
    (dict(model="Mixtral-8×7B", method="AlphaQ", effective_bits="3.5"), "4.23 81.51 83.38 55.80 74.67 76.10 74.29"),
    (dict(model="DeepSeekV2-Lite", method="Original", effective_bits="16"), "6.31 80.08 76.47 48.98 78.01 71.51 71.01"),
    (dict(model="DeepSeekV2-Lite", method="Uniform", effective_bits="2.5"), "8.14 76.66 71.34 35.84 72.44 69.46 65.15"),
    (dict(model="DeepSeekV2-Lite", method="AFG", effective_bits="2.5"), "– 74.32 69.20 37.57 67.88 63.80 62.55"),
    (dict(model="DeepSeekV2-Lite", method="PMQ", effective_bits="2.5"), "6.95 77.86 71.68 37.37 72.76 69.06 65.75"),
    (dict(model="DeepSeekV2-Lite", method="AlphaQ", effective_bits="2.5"), "6.64 78.02 73.77 39.22 73.38 69.30 66.74"),
    (dict(model="DeepSeekV2-Lite", method="Uniform", effective_bits="3.5"), "6.83 79.21 74.56 44.57 76.27 70.83 69.09"),
    (dict(model="DeepSeekV2-Lite", method="PMQ", effective_bits="3.5"), "6.57 79.63 75.26 45.83 76.97 71.04 69.75"),
    (dict(model="DeepSeekV2-Lite", method="AlphaQ", effective_bits="3.5"), "6.44 79.89 75.51 46.51 77.21 71.21 70.07"),
    (dict(model="Qwen1.5-MoE", method="Original", effective_bits="16"), "7.22 80.52 69.23 44.11 77.21 68.59 67.93"),
    (dict(model="Qwen1.5-MoE", method="Uniform", effective_bits="2.5"), "10.36 71.49 49.07 29.44 53.98 55.96 51.99"),
    (dict(model="Qwen1.5-MoE", method="AFG", effective_bits="2.5"), "– 77.53 61.07 31.20 72.77 62.12 60.94"),
    (dict(model="Qwen1.5-MoE", method="PMQ", effective_bits="2.5"), "9.01 77.58 60.56 36.26 70.69 65.82 62.18"),
    (dict(model="Qwen1.5-MoE", method="AlphaQ", effective_bits="2.5"), "8.14 78.21 66.97 42.72 71.81 66.12 65.17"),
    (dict(model="Qwen1.5-MoE", method="Uniform", effective_bits="3.5"), "8.13 79.31 66.81 41.51 74.52 67.54 65.94"),
    (dict(model="Qwen1.5-MoE", method="PMQ", effective_bits="3.5"), "7.42 80.31 69.02 43.81 77.13 68.50 67.75"),
    (dict(model="Qwen1.5-MoE", method="AlphaQ", effective_bits="3.5"), "7.38 80.46 69.15 44.33 77.70 68.55 68.04"),
    (dict(model="Qwen3-30B-A3B", method="Original", effective_bits="16"), "8.71 80.25 79.29 55.80 77.75 71.11 72.84"),
    (dict(model="Qwen3-30B-A3B", method="Uniform", effective_bits="2.5"), "10.29 78.07 75.93 50.07 71.72 68.01 68.76"),
    (dict(model="Qwen3-30B-A3B", method="PMQ", effective_bits="2.5"), "10.94 76.61 68.43 45.99 72.13 66.22 65.88"),
    (dict(model="Qwen3-30B-A3B", method="AlphaQ", effective_bits="2.5"), "9.27 78.34 75.87 50.35 74.49 68.71 69.56"),
],metric="accuracy",direction="higher")
table(10,"Table 2",[dict(benchmark=x) for x in ["MMLU","MATH","CEval","Avg."]],[
    (dict(method="BF16"), "53.40 21.40 31.06 35.29"),
    (dict(method="Uniform 3-bit", effective_bits="3"), "43.56 11.45 27.19 27.40"),
    (dict(method="PMQ (C4)", effective_bits="3"), "43.80 12.07 25.11 26.99"),
    (dict(method="PMQ (CEval-dev)", effective_bits="3"), "44.04 11.15 22.66 25.95"),
    (dict(method="PMQ (MATH)", effective_bits="3"), "44.43 12.82 22.96 26.74"),
    (dict(method="PMQ (C4+CEval-dev)", effective_bits="3"), "44.79 11.71 23.03 26.51"),
    (dict(method="PMQ (C4+MATH)", effective_bits="3"), "44.38 12.91 25.78 27.69"),
    (dict(method="PMQ (MATH+CEval-dev)", effective_bits="3"), "44.33 12.37 21.99 26.23"),
    (dict(method="AlphaQ", effective_bits="3"), "44.75 13.11 28.72 28.86"),
],model="OLMoE-1B-7B",metric="score", direction="higher")
table(10,"Table 3",six,[
    (dict(method="BF16"), "7.95 70.45"),
    (dict(method="Uniform 3-bit", effective_bits="3"), "11.78 64.73"),
    (dict(method="Noise-only", effective_bits="3"), "11.22 63.74"),
    (dict(method="Alpha-only", effective_bits="3"), "10.03 66.23"),
    (dict(method="Alpha+Noise (Direct)", effective_bits="3"), "9.56 66.81"),
    (dict(method="Alpha+Noise (Ours)", effective_bits="3"), "9.19 67.11"),
],model="OLMoE-1B-7B")
table(10,"Table 4",[dict(x,model=m) for m in ["Mixtral-8×7B","DeepSeekV2-Lite"] for x in six],[
    (dict(method="AlphaQ", protocol="Block", effective_bits="2.5"), "5.81 71.68 6.99 64.61"),
    (dict(method="AlphaQ", protocol="Global (Ours)", effective_bits="2.5"), "5.17 72.39 6.64 65.69"),
    (dict(method="AlphaQ", protocol="Block", effective_bits="3.5"), "4.71 72.56 6.59 68.72"),
    (dict(method="AlphaQ", protocol="Global (Ours)", effective_bits="3.5"), "4.23 75.98 6.44 69.03"),
])
table(10,"Table 5",[dict(effective_bits=b,protocol=p) for b in ["2","3"] for p in ["Expert","Layer"]],[
    (dict(model="Mixtral-8×7B"), "6.28 6.11 4.72 4.37"),
    (dict(model="DeepSeekV2-Lite"), "7.47 7.30 6.81 6.69"),
],method="AlphaQ",**ppl)
table(12,"Table 6",[dict(metric="Total time",unit="s"),dict(metric="Time per module",unit="ms")],[
    (dict(model="OLMoE-1B-7B"), "180.28 57.19"),
    (dict(model="Qwen3-30B-A3B"), "549.26 44.12"),
],benchmark="One offline pass",method="PL_Alpha_Hill",direction="lower")
coverage("Tables 1–6. Table 1 averages five tasks. Tables 3 and 4 average six. Excludes supplementary results.")
