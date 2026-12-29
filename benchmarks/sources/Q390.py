# Q390 | Q-VLM: Post-training Quantization for Large Vision-Language Models

table(
    9, "Table 2",
    [
        {"split": "NAT"},
        {"split": "SOC"},
        {"split": "LAN"},
        {"split": "TXT"},
        {"split": "IMG"},
        {"split": "NO"},
        {"split": "Average"},
    ],
    [
        ({"model": "LLaVA-7B","format": "FP","method": "FP"}, "89.39 96.06 85.64 88.71 87.65 88.50 89.81"),
        ({"model": "LLaVA-7B","format": "W6A6","method": "AWQ"}, "85.39 92.01 83.27 84.80 83.54 85.99 86.23"),
        ({"model": "LLaVA-7B","format": "W6A6","method": "QLoRA"}, "88.45 94.71 84.45 87.63 86.07 87.87 88.43"),
        ({"model": "LLaVA-7B","format": "W6A6","method": "Q-VLM"}, "89.43 95.73 84.00 88.71 87.51 87.25 89.34"),
        ({"model": "LLaVA-7B","format": "W4A4","method": "AWQ"}, "74.33 72.22 74.82 73.41 67.13 77.98 74.02"),
        ({"model": "LLaVA-7B","format": "W4A4","method": "QLoRA"}, "77.53 75.48 79.18 76.64 70.70 81.95 77.53"),
        ({"model": "LLaVA-7B","format": "W4A4","method": "Q-VLM"}, "80.86 75.93 80.73 80.01 72.48 83.90 79.79"),
        ({"model": "LLaVA-13B","format": "FP","method": "FP"}, "90.19 93.14 87.09 89.39 87.06 89.83 90.00"),
        ({"model": "LLaVA-13B","format": "W6A6","method": "AWQ"}, "88.03 92.60 84.00 86.02 85.18 86.41 87.57"),
        ({"model": "LLaVA-13B","format": "W6A6","method": "QLoRA"}, "88.87 92.89 85.64 87.59 86.56 87.53 88.87"),
        ({"model": "LLaVA-13B","format": "W6A6","method": "Q-VLM"}, "89.54 93.18 86.50 88.12 87.01 88.85 89.70"),
        ({"model": "LLaVA-13B","format": "W4A4","method": "AWQ"}, "80.71 70.61 78.49 79.46 70.76 81.82 77.91"),
        ({"model": "LLaVA-13B","format": "W4A4","method": "QLoRA"}, "79.62 71.43 82.45 78.25 68.42 85.30 78.64"),
        ({"model": "LLaVA-13B","format": "W4A4","method": "Q-VLM"}, "82.55 73.32 83.18 81.03 70.82 86.74 80.78"),
        ({"model": "MoE-LLaVA-1.6B","format": "FP","method": "FP"}, "64.01 58.57 63.30 62.80 54.78 66.97 62.68"),
        ({"model": "MoE-LLaVA-1.6B","format": "W6A6","method": "AWQ"}, "59.83 57.78 61.48 58.94 52.95 64.25 59.83"),
        ({"model": "MoE-LLaVA-1.6B","format": "W6A6","method": "QLoRA"}, "62.98 57.78 61.85 61.87 53.99 65.37 61.60"),
        ({"model": "MoE-LLaVA-1.6B","format": "W6A6","method": "Q-VLM"}, "64.14 58.68 62.85 62.80 55.23 66.69 62.46"),
        ({"model": "MoE-LLaVA-1.6B","format": "W4A4","method": "AWQ"}, "53.69 49.58 54.27 52.52 47.81 57.65 52.98"),
        ({"model": "MoE-LLaVA-1.6B","format": "W4A4","method": "QLoRA"}, "54.48 49.69 55.55 53.20 47.30 57.58 53.24"),
        ({"model": "MoE-LLaVA-1.6B","format": "W4A4","method": "Q-VLM"}, "55.06 51.94 56.27 54.57 48.03 58.34 54.72"),
    ],
    benchmark="Science QA",
    metric="Accuracy",
    direction="higher",
    protocol="LLaVA-v1.3 and MoE-LLaVA comparison",
)

table(
    10, "Table 3",
    [
        {"method": "FP"},
        {"method": "AWQ","format": "W6A6"},
        {"method": "QLoRA","format": "W6A6"},
        {"method": "Q-VLM","format": "W6A6"},
        {"method": "AWQ","format": "W4A4"},
        {"method": "QLoRA","format": "W4A4"},
        {"method": "Q-VLM","format": "W4A4"},
    ],
    [
        ({"model": "LLaVA-7B","benchmark": "SQA"}, "66.79 65.87 66.16 66.67 56.73 56.50 57.70"),
        ({"model": "LLaVA-7B","benchmark": "VizWiz"}, "49.87 48.51 49.23 49.86 44.29 44.73 45.82"),
        ({"model": "LLaVA-7B","benchmark": "VQA v2"}, "78.50 77.51 77.58 78.52 71.89 72.02 72.51"),
        ({"model": "LLaVA-13B","benchmark": "SQA"}, "71.61 71.37 71.52 72.27 68.13 68.04 68.84"),
        ({"model": "LLaVA-13B","benchmark": "VizWiz"}, "53.63 52.35 52.85 53.69 47.55 47.97 49.28"),
        ({"model": "LLaVA-13B","benchmark": "VQA v2"}, "79.94 78.83 79.25 79.65 71.55 72.19 73.02"),
    ],
    metric="VQA score",
    direction="higher",
    protocol="LLaVA-v1.5 comparison",
)

coverage("Extracted Table 2 (p. 9), Table 3 (p. 10). Science QA subsets are separate from the v1.5 task scores. Search and deployment costs remain untranscribed. Other tables, figures and appendix results remain outside this extraction.")
