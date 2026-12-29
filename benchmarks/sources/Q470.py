# Q470 | ExCP: Extreme LLM Checkpoint Compression via Weight-Momentum Joint Shrinking

table(
    7, "Table 2",
    [
        {"metric": "Top-1 Accuracy","unit": "%"},
        {"metric": "CR(Weights)","direction": "higher"},
        {"metric": "CR(Weights & Momentum)","direction": "higher"},
    ],
    [
        ({"method": "baseline"}, "71.36 1 1"),
        ({"method": "CNR+","notes": "Estimated CR for weights and momentum, marked * in Table 2."}, "71.57 7.82 1.41"),
        ({"method": "QD+","notes": "Estimated CR for weights and momentum, marked * in Table 2."}, "71.24 16.31 1.45"),
        ({"method": "DynaQuant","notes": "Estimated CR for weights and momentum, marked * in Table 2."}, "71.82 26.19 1.47"),
        ({"method": "ExCP","protocol": "Neither M2W nor W2M"}, "71.51 - 19.88"),
        ({"method": "ExCP","protocol": "M2W only"}, "71.53 - 25.54"),
        ({"method": "ExCP","protocol": "W2M only"}, "71.80 - 22.76"),
        ({"method": "ExCP","protocol": "M2W and W2M"}, "71.69 - 35.21"),
    ],
    model="ViT-L32",
    benchmark="ImageNet-1K",
    direction="higher",
)

table(
    7, "Table 3",
    [
        {"benchmark": "hellaswag"},
        {"benchmark": "arc-e"},
        {"benchmark": "piqa"},
        {"benchmark": "C3"},
        {"benchmark": "csl"},
        {"benchmark": "lambada"},
        {"benchmark": "Avg"},
    ],
    [
        ({"method": "Original model","checkpoint": "4.53G"}, "32.52 35.80 62.13 37.21 53.75 37.22 43.11"),
        ({"method": "Residual+7Zip","checkpoint": "3.40G"}, "32.52 35.80 62.13 37.21 53.75 37.22 43.11"),
        ({"method": "ExCP (Ours)","checkpoint": "0.06G"}, "31.95 37.04 62.62 36.22 52.50 37.24 42.93"),
    ],
    model="Pythia-410M",
    metric="Task score",
    direction="higher",
    protocol="Checkpoint compression during training",
)

table(
    8, "Table 4",
    [
        {"benchmark": "C-Eval"},
        {"benchmark": "CMMLU"},
        {"benchmark": "MMLU"},
        {"benchmark": "AGI-Eval"},
        {"benchmark": "BoolQ"},
        {"benchmark": "AX-b"},
        {"benchmark": "PIQA"},
        {"benchmark": "CSL"},
        {"benchmark": "EPRSTMT"},
        {"benchmark": "XSum"},
        {"benchmark": "LCSTS"},
        {"benchmark": "Avg"},
    ],
    [
        ({"method": "Ori","checkpoint": "14.64G","model": "PanGu-π-1B"}, "38.05 37.86 34.96 30.42 58.62 43.75 62.02 56.25 55.62 16.00 14.60 40.74"),
        ({"method": "ExCP","checkpoint": "0.59G","model": "PanGu-π-1B"}, "36.71 38.65 37.13 31.87 59.30 42.66 61.10 55.00 56.25 16.31 14.14 40.83"),
        ({"method": "Ori","checkpoint": "98.59G","model": "PanGu-π-7B"}, "59.91 59.97 61.84 54.04 64.59 56.88 77.31 63.12 90.00 19.59 16.61 56.71"),
        ({"method": "ExCP","checkpoint": "4.10G","model": "PanGu-π-7B"}, "61.32 60.14 62.37 55.11 68.44 52.90 77.91 63.75 90.00 19.24 16.77 57.09"),
    ],
    metric="Task score",
    direction="higher",
    protocol="Checkpoint compression during training",
)

coverage("Extracted Table 2 (p. 7), Table 3 (p. 7), Table 4 (p. 8). Table 4 includes generation tasks. Scores retain their reported scale, with checkpoint sizes in the checkpoint field. Table 5 ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
