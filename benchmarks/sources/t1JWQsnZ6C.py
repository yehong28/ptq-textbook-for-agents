# ICLR | t1JWQsnZ6C

table(
    5, "Table 1",
    [
        {"model": "Qwen 0.5B"},
        {"model": "Qwen 1.5B"},
        {"model": "Qwen 3B"},
        {"model": "Qwen 7B"},
        {"model": "Qwen 14B"},
        {"model": "Qwen Mean"},
    ],
    [
        ({"method": "LoRA (Hu et al., 2021)"}, "42.15 60.20 77.33 83.47 84.61 69.55"),
        ({"method": "AdaLoRA (Zhang et al., 2023)"}, "40.79 61.18 76.72 82.03 85.14 69.17"),
        ({"method": "QLoRA (Dettmers et al., 2023)","notes": "LoRA adapter with NF4 backbone."}, "41.62 60.42 76.50 83.32 84.69 69.31"),
        ({"method": "rsLoRA (Kalajdzievski, 2023)"}, "39.95 60.73 76.27 83.70 85.29 69.19"),
        ({"method": "DoRA (Liu et al., 2024)"}, "40.26 60.80 76.65 83.32 83.93 68.99"),
        ({"method": "LoRA+ (Hayou et al., 2024)"}, "24.64 39.20 2.50 0.00 - -"),
        ({"method": "PiSSA (Meng et al., 2024)"}, "2.05 24.34 36.47 - - -"),
        ({"method": "LoRA-GA (Wang et al., 2024) ♯","notes": "Rerun after code fix."}, "38.29 59.59 76.42 82.03 84.31 68.13"),
        ({"method": "VeRA (Kopiczko et al., 2024)"}, "28.58 28.96 51.71 58.45 - -"),
        ({"method": "OLoRA (Büyükakyüz, 2024)"}, "25.32 47.69 64.14 54.21 79.76 54.22"),
        ({"method": "Stable-LoRA (Wu et al., 2026)"}, "41.62 61.03 76.42 83.32 84.69 69.42"),
        ({"method": "LoRA (tuned LR)","protocol": "Oracle, best of five rates per scale"}, "42.15 61.03 77.18 83.47 85.60 69.89"),
        ({"method": "Stable-LoRA+ (Ours)","protocol": "Best protocol including seed selection"}, "42.61 61.94 77.33 83.70 85.14 70.14"),
    ],
    benchmark="GSM8K",
    metric="Accuracy",
    direction="higher",
    split="Full test (1,319 problems)",
    evaluator="Single greedy",
    unit="%",
    training="r=16, AdamW, 1 epoch on 10K MetaMathQA unless noted",
)

coverage("Extracted Table 1 (p. 5). Headline comparison with LR oracle and best-protocol rows distinguished. Dashes are unavailable cells. Repeated-seed and transfer tables are excluded. Other tables, figures and appendix results remain outside this extraction.")
