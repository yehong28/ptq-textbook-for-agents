# MxMoE: Mixed-precision Quantization for MoE with Accuracy and Performance Co-Design
names = ["ARC-Challenge","ARC-Easy","HellaSwag","LAMBADA-openai","LAMBADA-standard","PIQA","WinoGrande"]
avg = dict(benchmark=", ".join(names),metric="average accuracy",direction="higher")
wiki = dict(benchmark="WikiText-2",metric="perplexity",direction="lower")
tasks = [dict(benchmark=b,metric="accuracy",direction="higher") for b in names]
def config(model,method,w,a):
    row = dict(model=model,method=method,activation_bits=a)
    if method=="GPTQ⋆":
        row.update(weight_bits=w[0],effective_bits=w,group_size="128",notes="Random Hadamard preprocessing")
    elif method=="MxMoE":
        row.update(effective_bits=w,mixed_precision="Average W and A over MoE, attention kept at full precision",
                   calibration="128 WikiText2 training sequences of length 4096")
    else:
        row.update(weight_bits=w)
    return row
table(7, "Table 1", tasks+[avg,wiki], [
    (config("DeepSeekV2-Lite","Baseline","16","16"), "48.98 76.22 77.91 72.33 67.90 80.20 71.19 70.68 5.92"),
    (config("DeepSeekV2-Lite","GPTQ⋆","3.25","16"), "47.35 75.04 76.44 70.41 65.65 79.05 71.27 69.32 6.18"),
    (config("DeepSeekV2-Lite","GPTQ⋆","2.25","16"), "37.63 63.47 65.45 52.53 48.55 74.59 64.09 58.04 8.49"),
    (config("DeepSeekV2-Lite","QuaRot","4","4"), "41.81 67.51 74.12 50.01 45.86 75.52 63.38 59.74 8.44"),
    (config("DeepSeekV2-Lite","MxMoE","3.25","16"), "47.87 74.58 76.85 71.10 65.85 79.27 70.09 69.37 6.08"),
    (config("DeepSeekV2-Lite","MxMoE","2.25","16"), "40.36 68.86 68.63 59.56 54.01 75.08 67.80 62.04 7.01"),
    (config("DeepSeekV2-Lite","MxMoE","5","5"), "46.76 74.37 77.38 68.41 64.99 79.38 69.22 68.64 6.16"),
    (config("Qwen1.5-MoE","Baseline","16","16"), "44.03 69.53 77.26 71.28 64.62 80.47 69.30 68.07 6.79"),
    (config("Qwen1.5-MoE","GPTQ⋆","3.25","16"), "43.34 68.60 75.35 68.68 62.80 79.22 66.54 66.36 7.15"),
    (config("Qwen1.5-MoE","GPTQ⋆","2.25","16"), "30.89 47.14 60.77 43.72 34.81 69.97 56.20 49.07 11.19"),
    (config("Qwen1.5-MoE","QuaRot","4","4"), "27.13 40.74 57.10 35.61 25.33 66.43 51.93 43.47 18.44"),
    (config("Qwen1.5-MoE","MxMoE","3.25","16"), "43.77 66.04 75.92 69.71 62.82 79.11 68.03 66.49 7.02"),
    (config("Qwen1.5-MoE","MxMoE","2.25","16"), "31.66 53.28 62.80 56.43 51.00 71.33 61.25 55.39 8.79"),
    (config("Qwen1.5-MoE","MxMoE","5","5"), "42.92 66.04 76.27 70.06 63.40 80.58 67.80 66.72 7.01"),
    (config("Qwen2-MoE","Baseline","16","16"), "55.20 77.19 84.09 74.35 62.62 82.32 72.14 72.56 5.84"),
    (config("Qwen2-MoE","GPTQ⋆","3.25","16"), "53.67 75.88 82.90 73.36 63.24 81.01 70.96 71.57 6.11"),
    (config("Qwen2-MoE","GPTQ⋆","2.25","16"), "38.82 57.66 71.27 58.99 49.72 73.29 60.30 58.58 7.98"),
    (config("Qwen2-MoE","QuaRot","4","4"), "33.19 42.72 54.34 23.02 9.53 63.87 50.12 39.54 110.66"),
    (config("Qwen2-MoE","MxMoE","3.25","16"), "53.84 76.30 82.81 72.39 60.95 81.34 69.69 71.05 6.18"),
    (config("Qwen2-MoE","MxMoE","2.25","16"), "45.05 68.86 77.13 66.00 56.61 75.41 62.90 64.57 7.57"),
    (config("Qwen2-MoE","MxMoE","5","5"), "54.86 75.55 82.69 72.87 62.68 79.49 70.96 71.30 6.25"),
    (config("Mixtral-8×7B","Baseline","16","16"), "66.38 85.39 85.95 77.28 73.06 85.20 76.72 78.57 3.88"),
    (config("Mixtral-8×7B","GPTQ⋆","3.25","16"), "64.42 84.01 85.12 76.77 71.76 83.79 76.16 77.43 4.17"),
    (config("Mixtral-8×7B","GPTQ⋆","2.25","16"), "48.89 72.35 76.95 68.39 61.44 77.15 67.72 67.56 5.69"),
    (config("Mixtral-8×7B","QuaRot","4","4"), "50.60 68.69 75.65 40.95 38.83 76.88 61.01 58.94 9.06"),
    (config("Mixtral-8×7B","MxMoE","3.25","16"), "64.25 84.22 85.04 76.98 71.86 84.17 75.93 77.49 4.15"),
    (config("Mixtral-8×7B","MxMoE","2.25","16"), "48.98 72.77 77.44 68.68 62.18 76.28 68.90 67.89 5.63"),
    (config("Mixtral-8×7B","MxMoE","5","5"), "64.08 83.71 85.10 76.21 71.78 83.79 73.80 76.92 4.20"),
])
cols = [dict(protocol=scope+" allocation", **metric) for metric in [wiki,avg] for scope in ["Linear","Expert"]]
table(8, "Table 3", cols, [
    (dict(model="DeepSeek-V2-Lite"), "6.11 6.32 69.01 67.88"),
    (dict(model="Qwen1.5-MoE"), "6.95 6.98 67.35 67.11"),
], method="MxMoE", effective_bits="5",activation_bits="5", mixed_precision="Average 5-bit W and A")
coverage("Main-body Tables 1 and 3. Table 2 lists model architecture. Section 5.2 gives GPTQ nominal and average widths. The abstract identifies WikiText-2 perplexity. Plots and appendix results excluded.")
