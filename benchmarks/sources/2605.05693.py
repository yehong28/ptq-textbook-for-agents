# Saliency-Aware Regularized Quantization Calibration for Large Language Models
models = "LLaMA-7B LLaMA-13B LLaMA-30B LLaMA2-7B LLaMA2-13B DeepSeek-MoE-16B Qwen3-MoE-30B Mixtral-8x7B".split()
def variant(m, b):
    if m in ("FP16","BF16","FP16/BF16"):
        return dict(method=m, group_size=None)
    return dict(method=m,weight_bits=b,activation_bits="16",calibration="128 WikiText-2 training samples")

table(8,"Table 1",[dict(model=m,group_size="128" if i<5 else "64") for i,m in enumerate(models)],[
    (variant("FP16/BF16", "16"), "5.68 5.09 4.10 5.47 4.88 6.51 6.09 3.84"),
    (variant("GPTQ", "2"), "1378.39 237.32 27.33 1889.54 792.32 44.51 38.03 1079.31"),
    (variant("GPTAQ", "2"), "467.79 95.52 32.86 358.46 176.53 – – –"),
    (variant("SARQC-GBS(Identity)", "2"), "212.32 21.39 24.99 396.52 190.36 27.29 17.41 34.02"),
    (variant("SARQC-GBS(Saliency)", "2"), "62.64 19.89 14.70 225.01 117.67 22.83 16.69 31.48"),
    (variant("GPTQ", "3"), "7.03 5.77 4.99 6.80 6.71 7.21 9.66 4.86"),
    (variant("GPTAQ", "3"), "6.68 5.82 4.96 6.65 6.65 – – –"),
    (variant("SARQC-GBS(Identity)", "3"), "6.95 5.65 4.77 7.49 6.36 7.15 6.91 4.72"),
    (variant("SARQC-GBS(Saliency)", "3"), "6.70 5.71 4.72 6.63 6.40 7.08 6.88 4.70"),
    (variant("AWQ", "4"), "5.81 5.20 4.21 5.62 4.97 7.42 6.80 4.03"),
    (variant("GPTQ", "4"), "6.73 5.27 4.25 5.72 5.19 6.63 8.86 4.08"),
    (variant("GPTAQ", "4"), "5.95 5.24 4.25 5.68 10.63 – – –"),
    (variant("SARQC-GS(Identity)", "4"), "5.80 5.18 4.21 5.61 4.96 7.17 6.75 4.02"),
    (variant("SARQC-GS(Saliency)", "4"), "5.77 5.17 4.20 5.60 4.96 6.93 6.71 4.00"),
    (variant("SARQC-GBS(Identity)", "4"), "6.01 5.23 4.22 5.97 5.16 6.65 6.30 4.06"),
    (variant("SARQC-GBS(Saliency)", "4"), "5.88 5.22 4.21 5.65 5.05 6.62 6.27 4.02"),
], benchmark="WikiText-2",split="test",metric="perplexity",direction="lower")
tasks = [dict(benchmark=x) for x in "PIQA HellaSwag MMLU HumanEval BoolQ WinoGrande ARC-E ARC-C Avg.".split()]
table(8, "Table 2", tasks, [
    (variant("FP16", "4"), "78.13 57.12 41.80 12.80 79.27 69.46 75.46 43.00 57.13"),
    (variant("AWQ", "4"), "77.58 56.58 40.43 11.59 79.94 68.19 74.96 41.72 56.37"),
    (variant("GPTQ", "4"), "77.48 56.07 38.40 12.20 78.10 69.77 73.86 40.70 55.82"),
    (variant("GPTAQ", "4"), "76.88 56.03 39.14 10.37 76.97 68.67 74.16 40.61 55.35"),
    (variant("SARQC-GS(Identity)", "4"), "77.80 56.36 42.02 15.24 79.82 68.11 74.33 41.81 56.94"),
    (variant("SARQC-GS(Saliency)", "4"), "78.02 56.33 40.89 16.46 80.15 69.22 75.76 42.32 57.39"),
    (variant("SARQC-GBS(Identity)", "4"), "77.58 56.16 39.21 14.63 76.70 69.77 75.63 42.24 56.49"),
    (variant("SARQC-GBS(Saliency)", "4"), "78.18 56.11 39.90 14.63 79.08 70.32 74.71 43.52 57.06"),
], model="LLaMA2-7B",group_size="128",metric="accuracy",direction="higher",unit="%",shots="0")
table(8, "Table 2", tasks, [
    (variant("FP16", "4"), "79.49 60.21 52.41 18.90 82.11 72.53 78.96 47.35 61.49"),
    (variant("AWQ", "4"), "78.35 59.74 51.44 14.63 81.99 72.45 78.79 45.39 60.35"),
    (variant("GPTQ", "4"), "77.58 58.14 46.25 14.02 78.96 69.46 76.81 44.97 58.27"),
    (variant("GPTAQ", "4"), "77.64 58.63 46.99 14.02 79.30 71.11 77.27 45.39 58.79"),
    (variant("SARQC-GS(Identity)", "4"), "78.56 60.07 51.64 16.46 81.80 72.77 78.96 46.25 60.81"),
    (variant("SARQC-GS(Saliency)", "4"), "79.11 59.94 51.65 16.46 81.99 73.64 79.17 45.99 60.99"),
    (variant("SARQC-GBS(Identity)", "4"), "78.02 58.11 46.19 16.46 81.25 70.48 77.53 45.90 59.24"),
    (variant("SARQC-GBS(Saliency)", "4"), "78.13 59.30 48.13 15.24 80.34 71.90 78.24 46.84 59.77"),
], model="LLaMA2-13B",group_size="128",metric="accuracy",direction="higher",unit="%",shots="0")
table(8, "Table 2", tasks, [
    (variant("BF16", "4"), "78.73 58.10 38.21 27.44 74.07 70.01 74.87 43.94 58.17"),
    (variant("AWQ", "4"), "78.24 57.06 34.38 20.12 61.41 67.25 70.96 40.44 53.73"),
    (variant("GPTQ", "4"), "78.67 57.06 37.55 24.39 73.43 69.38 73.70 42.83 57.13"),
    (variant("SARQC-GS(Identity)", "4"), "78.56 57.66 36.55 25.00 66.51 67.96 71.51 41.55 55.66"),
    (variant("SARQC-GS(Saliency)", "4"), "78.94 58.33 36.45 23.78 67.68 68.90 72.90 42.58 56.20"),
    (variant("SARQC-GBS(Identity)", "4"), "78.24 57.59 36.23 23.78 73.52 70.24 74.54 43.34 57.19"),
    (variant("SARQC-GBS(Saliency)", "4"), "78.89 57.54 37.32 25.00 74.04 69.77 74.33 43.43 57.54"),
], model="DeepSeek-MoE-16B",group_size="64",metric="accuracy",direction="higher",unit="%",shots="0")
table(8, "Table 2", tasks, [
    (variant("BF16", "4"), "79.82 62.35 78.76 50.61 80.61 72.14 80.05 54.01 69.79"),
    (variant("AWQ", "4"), "79.54 60.05 75.73 50.00 79.63 70.56 79.50 49.74 68.09"),
    (variant("GPTQ", "4"), "78.62 58.74 76.99 50.00 79.69 69.93 78.24 51.37 67.95"),
    (variant("SARQC-GS(Identity)", "4"), "78.89 60.19 75.64 51.22 80.49 70.80 79.63 48.46 68.16"),
    (variant("SARQC-GS(Saliency)", "4"), "79.76 60.43 75.59 52.44 80.73 71.11 80.09 50.34 68.81"),
    (variant("SARQC-GBS(Identity)", "4"), "80.85 60.31 77.46 53.66 79.02 72.77 80.39 53.07 69.69"),
    (variant("SARQC-GBS(Saliency)", "4"), "81.18 61.67 77.01 58.54 81.10 73.09 81.10 52.65 70.79"),
], model="Qwen3-MoE-30B",group_size="64",metric="accuracy",direction="higher",unit="%",shots="0")
table(8, "Table 2", tasks, [
    (variant("BF16", "4"), "82.54 65.10 68.12 39.63 85.90 77.19 83.71 56.74 69.87"),
    (variant("AWQ", "4"), "81.99 64.21 67.32 35.98 84.22 76.09 83.42 56.48 68.71"),
    (variant("GPTQ", "4"), "80.96 63.68 66.05 35.98 85.20 76.09 82.32 55.46 68.22"),
    (variant("SARQC-GS(Identity)", "4"), "82.15 64.28 66.93 34.15 84.10 76.80 83.21 56.91 68.57"),
    (variant("SARQC-GS(Saliency)", "4"), "82.26 64.33 67.51 37.20 84.43 76.64 83.29 57.59 69.16"),
    (variant("SARQC-GBS(Identity)", "4"), "81.39 64.06 66.21 35.37 85.69 76.32 82.49 54.69 68.28"),
    (variant("SARQC-GBS(Saliency)", "4"), "82.05 64.42 66.83 35.98 85.57 77.35 82.87 56.06 68.89"),
], model="Mixtral-8x7B",group_size="64",metric="accuracy",direction="higher",unit="%",shots="0")
coverage("Tables 1 and 2, all precision settings and benchmark columns. Excludes calibration and integration figures.")
