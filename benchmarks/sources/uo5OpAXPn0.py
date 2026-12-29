# ICLR | uo5OpAXPn0

table(
    7, "Table 1",
    [
        {"benchmark": "AIME 2026"},
        {"benchmark": "HMMT"},
        {"benchmark": "IMO-Ans"},
        {"benchmark": "GPQA-D"},
        {"benchmark": "MMLU-Pro"},
        {"benchmark": "LCB-v6"},
    ],
    [
        ({"method": "FP32","model": "Qwen3.6-35B-A3B","effective_bits": "32"}, "85.46 57.57 50.29 81.97 84.66 86.95"),
        ({"method": "FP16","model": "Qwen3.6-35B-A3B","effective_bits": "16"}, "84.58 55.82 49.42 82.13 84.61 86.80"),
        ({"method": "BF16","model": "Qwen3.6-35B-A3B","effective_bits": "16"}, "79.71 54.97 43.71 81.66 84.65 84.10"),
        ({"method": "FP8 (E4M3)","model": "Qwen3.6-35B-A3B","effective_bits": "9.0"}, "29.27 14.06 10.23 76.26 77.66 15.02"),
        ({"method": "INT8","model": "Qwen3.6-35B-A3B","effective_bits": "9.0"}, "18.48 20.12 16.38 79.48 83.88 32.23"),
        ({"method": "INT8+SR","model": "Qwen3.6-35B-A3B","effective_bits": "9.0"}, "63.98 50.09 39.31 81.89 84.59 64.51"),
        ({"method": "NVFP4","model": "Qwen3.6-35B-A3B","effective_bits": "4.5"}, "0.03 0.05 0.98 16.57 9.31 1.02"),
        ({"method": "INT4","model": "Qwen3.6-35B-A3B","effective_bits": "6.0"}, "0.07 0.14 1.03 28.69 32.19 0.85"),
        ({"method": "INT4+SR","model": "Qwen3.6-35B-A3B","effective_bits": "6.0"}, "0.03 0.09 1.02 24.59 13.28 0.02"),
        ({"method": "DAMP INT8","model": "Qwen3.6-35B-A3B","effective_bits": "9.9"}, "83.82 55.11 48.89 82.05 84.57 85.67"),
        ({"method": "FP32","model": "Kimi-Linear-48B-A3B-Instruct","effective_bits": "32"}, "62.34 38.02 28.04 64.17 68.48 61.17"),
        ({"method": "FP16","model": "Kimi-Linear-48B-A3B-Instruct","effective_bits": "16"}, "63.07 37.83 28.10 64.74 68.42 60.58"),
        ({"method": "BF16","model": "Kimi-Linear-48B-A3B-Instruct","effective_bits": "16"}, "58.56 32.77 25.37 63.48 68.51 60.79"),
        ({"method": "FP8 (E4M3)","model": "Kimi-Linear-48B-A3B-Instruct","effective_bits": "9.0"}, "29.47 13.16 11.20 54.26 56.90 22.16"),
        ({"method": "INT8","model": "Kimi-Linear-48B-A3B-Instruct","effective_bits": "9.0"}, "49.90 27.08 22.21 63.22 68.37 57.97"),
        ({"method": "INT8+SR","model": "Kimi-Linear-48B-A3B-Instruct","effective_bits": "9.0"}, "58.07 32.05 24.67 62.61 68.47 59.49"),
        ({"method": "NVFP4","model": "Kimi-Linear-48B-A3B-Instruct","effective_bits": "4.5"}, "3.38 1.47 3.31 46.75 58.47 6.04"),
        ({"method": "INT4","model": "Kimi-Linear-48B-A3B-Instruct","effective_bits": "6.0"}, "7.50 2.46 6.53 46.65 61.00 0.79"),
        ({"method": "INT4+SR","model": "Kimi-Linear-48B-A3B-Instruct","effective_bits": "6.0"}, "0.52 0.47 2.42 40.02 55.68 2.49"),
        ({"method": "DAMP INT8","model": "Kimi-Linear-48B-A3B-Instruct","effective_bits": "9.9"}, "62.94 38.54 27.75 64.56 68.64 61.02"),
    ],
    metric="Accuracy",
    direction="higher",
    unit="%",
    notes="Effective state-storage bits include scales and zero points. SR denotes scaling and reordering.",
)

table(
    8, "Table 2",
    [
        {"benchmark": "AIME 2026"},
        {"benchmark": "HMMT"},
    ],
    [
        ({"method": "FP32","effective_bits": "32"}, "96.88 97.92"),
        ({"method": "BF16","effective_bits": "16"}, "97.29 96.78"),
        ({"method": "FP8","effective_bits": "9.0"}, "59.83 40.91"),
        ({"method": "INT8","effective_bits": "9.0"}, "89.17 82.58"),
        ({"method": "INT8+SR","effective_bits": "9.0"}, "93.96 91.67"),
        ({"method": "INT4","effective_bits": "6.0"}, "4.38 7.58"),
        ({"method": "DAMP INT8","effective_bits": "9.9"}, "97.50 97.35"),
    ],
    metric="Accuracy",
    direction="higher",
    unit="%",
    model="Kimi-K3",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 8). Reasoning, code and Kimi-K3 quality results. Serving and matched-budget ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
