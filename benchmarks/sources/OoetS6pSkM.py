# ICLR | OoetS6pSkM

table(
    7, "Table 1",
    [
        {"benchmark": "LCB v6"},
        {"benchmark": "EvalPlus"},
        {"benchmark": "AIME 26"},
        {"benchmark": "MATH-500"},
        {"benchmark": "HMMT"},
        {"benchmark": "GPQA-D"},
        {"benchmark": "IFBench"},
        {"benchmark": "Avg."},
    ],
    [
        ({"method": "FP32","model": "Qwen3.8-27B"}, "85.31 84.87 87.71 97.60 74.24 80.81 53.67 80.60"),
        ({"method": "FP32","model": "Kimi-Linear-48B-A3B-Instruct"}, "54.52 76.75 68.33 93.25 45.08 69.70 23.00 61.52"),
        ({"method": "INT8","model": "Qwen3.8-27B"}, "72.23 80.26 78.54 97.00 58.71 75.25 41.00 71.86"),
        ({"method": "INT8","model": "Kimi-Linear-48B-A3B-Instruct"}, "52.61 75.46 51.88 92.45 35.61 62.88 21.25 56.02"),
        ({"method": "INT6","model": "Qwen3.8-27B"}, "30.43 69.00 33.96 87.40 16.67 51.52 26.33 45.04"),
        ({"method": "INT6","model": "Kimi-Linear-48B-A3B-Instruct"}, "42.37 71.96 22.71 88.00 17.42 57.83 19.58 45.70"),
        ({"method": "INT4","model": "Qwen3.8-27B"}, "7.87 31.55 0.00 34.00 0.00 4.04 11.67 12.73"),
        ({"method": "INT4","model": "Kimi-Linear-48B-A3B-Instruct"}, "28.82 46.86 0.00 45.80 0.00 14.58 15.33 21.63"),
        ({"method": "STEPQuant@6bit","model": "Qwen3.8-27B"}, "85.42 85.54 87.24 97.35 73.30 80.87 54.42 80.59"),
        ({"method": "STEPQuant@6bit","model": "Kimi-Linear-48B-A3B-Instruct"}, "54.86 76.57 67.71 93.60 46.21 68.43 22.92 61.47"),
        ({"method": "STEPQuant@4bit","model": "Qwen3.8-27B"}, "86.35 84.87 86.25 97.00 73.86 81.57 53.67 80.51"),
        ({"method": "STEPQuant@4bit","model": "Kimi-Linear-48B-A3B-Instruct"}, "53.29 74.54 59.17 92.60 43.56 64.14 22.33 58.52"),
    ],
    metric="Accuracy",
    direction="higher",
    unit="%",
    format="BF16 weights",
)

table(
    7, "Table 2",
    [
        {"benchmark": "MMLU"},
        {"benchmark": "ARC-C"},
        {"benchmark": "OpenBookQA"},
        {"benchmark": "HellaSwag"},
        {"benchmark": "WinoGrande"},
        {"benchmark": "LAMBADA"},
        {"benchmark": "Avg."},
    ],
    [
        ({"method": "FP32","model": "Qwen3.8-27B"}, "82.25 96.93 95.40 93.15 90.06 68.91 87.78"),
        ({"method": "FP32","model": "Kimi-Linear-48B-A3B-Instruct"}, "71.21 91.64 88.60 67.42 55.88 35.40 68.36"),
        ({"method": "INT8","model": "Qwen3.8-27B"}, "82.19 96.16 94.60 92.00 87.69 64.89 86.25"),
        ({"method": "INT8","model": "Kimi-Linear-48B-A3B-Instruct"}, "70.67 91.98 88.40 66.78 55.80 33.17 67.80"),
        ({"method": "INT6","model": "Qwen3.8-27B"}, "78.86 94.28 92.80 87.72 79.79 61.50 82.49"),
        ({"method": "INT6","model": "Kimi-Linear-48B-A3B-Instruct"}, "67.73 87.54 83.40 61.77 41.28 26.37 61.35"),
        ({"method": "INT4","model": "Qwen3.8-27B"}, "78.80 73.63 77.60 60.51 46.57 57.31 65.74"),
        ({"method": "INT4","model": "Kimi-Linear-48B-A3B-Instruct"}, "57.36 69.37 72.80 19.88 17.36 16.67 42.24"),
        ({"method": "STEPQuant@6bit","model": "Qwen3.8-27B"}, "82.23 96.67 95.80 93.01 89.19 68.35 87.54"),
        ({"method": "STEPQuant@6bit","model": "Kimi-Linear-48B-A3B-Instruct"}, "71.21 90.61 89.40 68.77 57.70 35.20 68.82"),
        ({"method": "STEPQuant@4bit","model": "Qwen3.8-27B"}, "82.07 96.84 95.80 93.08 89.50 68.50 87.63"),
        ({"method": "STEPQuant@4bit","model": "Kimi-Linear-48B-A3B-Instruct"}, "71.08 90.96 88.80 67.95 54.93 34.93 68.11"),
    ],
    metric="Accuracy",
    direction="higher",
    unit="%",
    format="BF16 weights",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 7). Methods specify recurrent-state precision. Tables with AWQ weights and component ablations remain untranscribed. Other tables, figures and appendix results remain outside this extraction.")
