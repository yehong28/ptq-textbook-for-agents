tasks=[dict(benchmark=b) for b in "Math-500 GSM8K ARC-C ARC-E BoolQ HellaSwag PIQA MMLU WinoG".split()]
shared=dict(metric="accuracy",direction="higher",unit="%",hardware="1 NVIDIA A100 80GB",evaluator="Gao et al. (2024)")
ptq=dict(method="PTQTP",weight_bits="1.58",format="ternary",training="No fine-tuning",calibration="No task-specific calibration",mixed_precision="All linear layers")
table(8,"Table 2",tasks,list(zip([
    dict(method="Baseline-FP16",format="FP16",weight_bits="16"),
    dict(method="AWQ",weight_bits="4"),dict(method="GPTQ",weight_bits="3"),
    dict(method="PBLLM",weight_bits="1.05"),dict(method="BiLLM",weight_bits="1.05"),
    dict(method="ARB-LLM RC",weight_bits="1.05"),ptq],['86.60 89.39 95.25 90.83 89.45 88.09 81.07 79.38 68.90',
 '85.20 89.31 94.24 91.18 89.11 87.14 79.82 78.50 67.64',
 '0.00 2.12 7.46 10.41 7.22 19.95 10.77 21.34 26.44',
 '0.00 1.21 4.75 7.76 29.14 7.38 25.46 12.11 49.57',
 '0.00 0.83 50.17 4.76 49.39 22.15 7.40 24.40 49.96',
 '1.80 32.22 76.95 82.01 80.00 50.01 69.91 54.08 50.36',
 '82.40 85.44 93.56 88.54 89.02 85.12 79.05 76.18 67.88'])),model="Qwen3-14B",**shared)
models=["LLaMA3.2 (1B)","Qwen2.5 (1.5B)","Qwen3 (1.7B)","SmolLM2 (1.7B)","MiniCPM (2B)","BitNet-b1.58 (2B)","LLaMA3.2 (3B)","Qwen3 (1.7B)","Qwen2.5 (3B)","LLaMA3.2 (3B)","Qwen3 (4B)"]
quoted=dict(method="BitNet-b1.58",weight_bits="1.58",training="QAT",hardware=None,evaluator=None,notes="Claimed by BitNet-b1.58 paper")
table(8,"Table 3",tasks,[(dict(quoted if i==5 else ptq if i>=7 else dict(method="Instruction-tuned baseline"),model=m),v)
    for i,(m,v) in enumerate(zip(models,['14.40 46.47 55.93 69.84 62.20 40.12 58.16 46.81 50.04',
 '56.20 64.67 71.86 89.59 79.48 61.88 75.73 61.91 55.80',
 '72.20 74.60 82.71 80.07 78.59 57.76 67.36 60.63 50.75',
 '21.00 50.19 49.15 76.01 67.25 50.41 67.57 49.73 50.04',
 '0.60 56.48 62.03 26.46 79.76 26.49 53.75 52.08 54.22',
 '43.40 58.38 49.91 74.79 80.18 68.44 77.09 53.17 71.90',
 '45.20 77.56 80.68 88.36 80.89 63.75 71.38 62.24 53.75',
 '43.80 54.21 51.53 70.02 27.55 37.92 57.89 43.82 51.07',
 '42.80 62.47 75.93 85.54 78.38 60.87 66.32 56.80 56.27',
 '34.20 65.81 74.92 82.89 74.34 55.61 64.42 55.08 51.85',
 '82.60 87.79 76.95 86.60 84.13 71.02 73.18 63.65 53.67']))],**shared)
coverage("Tables 2–3. Table 1's multi-model columns interleave in the archive and still need checking against the page image. Narrative scores not exhausted.")
