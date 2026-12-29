# NormSub: Normalization-Affine Subspace Adaptation for Quantization Recovery
vision = [dict(weight_bits=b, activation_bits="4") for b in ("4","3")]
quality = dict(unit="%", direction="higher")
table(8, "Table 1", [dict(method="FP32")], [(dict(model="MobileNetV2"), "71.87")], benchmark="ImageNet-1K", metric="accuracy", **quality)
table(8, "Table 1", vision, [
    (dict(method="RTN"), "0.33 0.11"),
    (dict(method="NormSub (RTN)"), "66.11 51.07"),
    (dict(method="QDrop"), "60.71 51.75"),
    (dict(method="NormSub (QDrop)"), "62.91 53.45"),
], model="MobileNetV2", benchmark="ImageNet-1K", metric="accuracy", **quality)
table(8, "Table 2", [dict(method="FP32")], [(dict(model="U-Net"), "68.52")], benchmark="Cityscapes", metric="mIoU", **quality)
table(8, "Table 2", vision, [
    (dict(method="RTN"), "3.27 1.24"),
    (dict(method="NormSub (RTN)"), "67.21 59.07"),
    (dict(method="QDrop"), "66.45 58.21"),
    (dict(method="NormSub (QDrop)"), "66.78 61.36"),
], model="U-Net", benchmark="Cityscapes", metric="mIoU", **quality)
models = ["Llama2-7B", "Llama3-8B", "Qwen3-8B", "OLMoE-1B-7B", "Qwen3-30B-A3B"]
ppl = [dict(benchmark=b, metric="perplexity", direction="lower") for b in ("WikiText-2", "C4")]
tasks = [dict(benchmark=b, metric="accuracy", shots="0", **quality) for b in "PIQA ARC-E ARC-C HellaSwag WinoGrande BoolQ Avg6".split()]
table(8, "Table 3", ppl + tasks[-1:], [
    (dict(model=models[1], method="PTQ", weight_bits="3", activation_bits="16"), "8.33 13.10 68.83"),
    (dict(model=models[1], method="PTQ + NormSub-Post", weight_bits="3", activation_bits="16"), "7.89 12.21 70.08"),
    (dict(model=models[1], method="NormSub-Pre + PTQ reconstruction", weight_bits="3", activation_bits="16"), "8.28 12.87 68.89"),
    (dict(model=models[1], method="NormSub", weight_bits="3", activation_bits="16"), "7.87 12.13 70.05"),
    (dict(model=models[1], method="PTQ", weight_bits="2", activation_bits="4", kv_bits="4"), "18.07 50.56 46.81"),
    (dict(model=models[1], method="PTQ + NormSub-Post", weight_bits="2", activation_bits="4", kv_bits="4"), "12.83 30.35 52.49"),
    (dict(model=models[1], method="NormSub-Pre + PTQ reconstruction", weight_bits="2", activation_bits="4", kv_bits="4"), "13.93 37.96 48.72"),
    (dict(model=models[1], method="NormSub", weight_bits="2", activation_bits="4", kv_bits="4"), "12.31 28.86 53.44"),
    (dict(model=models[2], method="PTQ", weight_bits="3", activation_bits="16"), "11.29 17.09 71.87"),
    (dict(model=models[2], method="PTQ + NormSub-Post", weight_bits="3", activation_bits="16"), "10.60 16.38 72.17"),
    (dict(model=models[2], method="NormSub-Pre + PTQ reconstruction", weight_bits="3", activation_bits="16"), "10.74 16.42 72.31"),
    (dict(model=models[2], method="NormSub", weight_bits="3", activation_bits="16"), "10.51 16.15 72.34"),
    (dict(model=models[2], method="PTQ", weight_bits="2", activation_bits="4", kv_bits="4"), "18.71 38.27 49.62"),
    (dict(model=models[2], method="PTQ + NormSub-Post", weight_bits="2", activation_bits="4", kv_bits="4"), "12.73 26.80 56.47"),
    (dict(model=models[2], method="NormSub-Pre + PTQ reconstruction", weight_bits="2", activation_bits="4", kv_bits="4"), "12.99 27.99 55.28"),
    (dict(model=models[2], method="NormSub", weight_bits="2", activation_bits="4", kv_bits="4"), "12.03 25.37 58.05"),
], group_size="128", notes="200 updates per affine stage.")
table(9, "Table 4", ppl + tasks, [
    (dict(model=models[0], method="FP16", weight_bits="16", group_size=None), "5.47 7.27 78.9 74.6 46.1 75.9 69.2 77.7 70.4"),
    (dict(model=models[0], method="RTN"), "8.22 11.53 76.3 66.5 40.6 68.7 65.8 67.5 64.2"),
    (dict(model=models[0], method="NormSub (RTN)"), "7.40 10.29 77.4 68.9 41.9 71.0 66.2 70.9 66.1"),
    (dict(model=models[0], method="AWQ"), "6.79 8.93 77.1 69.9 41.8 71.2 67.7 71.5 66.3"),
    (dict(model=models[0], method="NormSub (AWQ)"), "6.47 8.55 77.5 70.8 43.1 72.4 67.3 72.9 67.3"),
    (dict(model=models[0], method="GPTQ"), "6.75 13.72 76.8 66.5 39.7 68.3 67.5 68.9 64.6"),
    (dict(model=models[0], method="NormSub (GPTQ)"), "6.28 8.31 77.3 66.3 41.6 72.1 67.8 69.4 65.8"),
    (dict(model=models[0], method="GPTAQ"), "6.81 8.40 77.8 69.2 40.7 71.9 67.6 71.5 66.5"),
    (dict(model=models[0], method="NormSub (GPTAQ)"), "6.27 8.16 78.3 70.5 40.8 72.3 66.7 71.3 66.7"),
    (dict(model=models[0], method="ResComp"), "6.25 8.19 77.4 69.5 41.5 72.3 67.4 71.5 66.6"),
    (dict(model=models[0], method="NormSub (ResComp)"), "6.18 8.12 77.5 69.6 42.8 72.9 67.1 73.0 67.2"),
    (dict(model=models[1], method="FP16", weight_bits="16", group_size=None), "6.14 9.45 80.9 77.7 53.2 79.2 72.9 81.2 74.2"),
    (dict(model=models[1], method="RTN"), "29.21 43.1 68.5 50.1 35.4 53.5 58.8 63.7 55.0"),
    (dict(model=models[1], method="NormSub (RTN)"), "15.1 22.0 73.2 57.5 35.4 63.2 63.3 67.0 59.9"),
    (dict(model=models[1], method="AWQ"), "9.53 14.74 76.1 69.2 42.2 71.4 69.0 78.2 67.7"),
    (dict(model=models[1], method="NormSub (AWQ)"), "8.97 14.09 77.8 71.0 44.5 71.6 70.1 76.3 68.6"),
    (dict(model=models[1], method="GPTQ"), "8.33 13.11 77.5 70.6 43.7 71.9 71.4 77.9 68.8"),
    (dict(model=models[1], method="NormSub (GPTQ)"), "7.87 12.13 78.1 72.3 44.2 74.2 72.3 79.2 70.1"),
    (dict(model=models[1], method="GPTAQ"), "8.13 12.77 77.3 69.3 43.6 61.9 72.0 77.7 67.0"),
    (dict(model=models[1], method="NormSub (GPTAQ)"), "7.85 12.28 77.3 69.7 44.6 67.8 72.5 78.1 68.3"),
    (dict(model=models[1], method="ResComp"), "7.77 12.25 77.7 73.8 45.7 74.6 72.3 79.1 70.5"),
    (dict(model=models[1], method="NormSub (ResComp)"), "7.62 12.08 79.2 75.2 48.1 75.3 72.4 77.2 71.2"),
    (dict(model=models[2], method="FP16", weight_bits="16", group_size=None), "9.72 15.40 77.8 80.9 56.7 74.9 67.8 86.6 74.1"),
    (dict(model=models[2], method="RTN"), "23.54 33.86 68.2 58.7 35.3 54.6 54.9 63.9 55.9"),
    (dict(model=models[2], method="NormSub (RTN)"), "16.56 23.64 73.9 68.8 43.5 63.7 63.2 76.6 65.0"),
    (dict(model=models[2], method="AWQ"), "12.11 18.49 74.3 71.3 45.8 67.8 63.3 82.5 67.5"),
    (dict(model=models[2], method="NormSub (AWQ)"), "11.50 17.44 74.8 71.6 46.9 68.5 64.8 82.9 68.3"),
    (dict(model=models[2], method="GPTQ"), "11.29 17.09 76.9 76.8 50.9 71.6 69.2 85.8 71.9"),
    (dict(model=models[2], method="NormSub (GPTQ)"), "10.51 16.15 76.8 76.8 52.1 72.6 69.4 85.8 72.3"),
    (dict(model=models[2], method="GPTAQ"), "11.37 17.13 75.7 72.2 48.7 70.9 67.9 85.7 70.2"),
    (dict(model=models[2], method="NormSub (GPTAQ)"), "10.68 16.42 76.3 72.1 48.9 71.5 68.5 85.0 70.4"),
    (dict(model=models[2], method="ResComp"), "11.66 17.45 76.6 77.6 53.2 70.7 67.3 84.7 71.7"),
    (dict(model=models[2], method="NormSub (ResComp)"), "10.51 16.15 77.5 78.3 54.6 71.3 67.9 84.7 72.4"),
], weight_bits="3", activation_bits="16", group_size="128", notes="NormSub uses the full pipeline. ResComp has a GPTAQ base.")
table(9, "Table 5", ppl + tasks, [
    (dict(model=models[3], method="FP16", weight_bits="16", group_size=None), "6.65 12.14 79.7 76.9 48.5 78.2 69.7 70.3 70.6"),
    (dict(model=models[3], method="GPTQ"), "8.32 13.45 78.3 70.4 45.9 74.1 69.4 69.4 67.9"),
    (dict(model=models[3], method="GPTQ + NormSub-Post"), "8.22 13.31 78.1 71.5 46.1 74.3 68.7 69.5 68.1"),
    (dict(model=models[4], method="FP16", weight_bits="16", group_size=None), "8.71 14.05 80.5 79.3 56.6 77.7 69.4 88.6 75.4"),
    (dict(model=models[4], method="GPTQ"), "10.33 15.86 77.7 72.3 53.6 74.2 68.3 87.7 72.3"),
    (dict(model=models[4], method="GPTQ + NormSub-Post"), "9.19 14.47 78.3 73.6 54.6 75.1 68.2 87.9 73.0"),
], weight_bits="3", activation_bits="16", group_size="128", notes="MoE routers and KV caches unquantized.")
coverage("Main Tables 1–5 covering vision, stage controls, dense language models and MoE post-adaptation. Additional tables and appendix excluded.")
