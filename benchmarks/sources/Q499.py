# Q499 | PRAC: Principal-Random Subspace for LLM Activation Compression and Memory-Efficient Training

table(
    8, "Table 3",
    [
        {"model": "LLaMA-130M","benchmark": "C4","protocol": "B / S = 128/256","metric": "Perplexity","direction": "lower","split": "validation"},
        {"model": "LLaMA-130M","benchmark": "C4","protocol": "B / S = 128/256","metric": "Peak memory","direction": "lower","unit": "GB"},
        {"model": "LLaMA-350M","benchmark": "C4","protocol": "B / S = 128/256","metric": "Perplexity","direction": "lower","split": "validation"},
        {"model": "LLaMA-350M","benchmark": "C4","protocol": "B / S = 128/256","metric": "Peak memory","direction": "lower","unit": "GB"},
        {"model": "LLaMA-1B","benchmark": "C4","protocol": "B / S = 128/256","metric": "Perplexity","direction": "lower","split": "validation"},
        {"model": "LLaMA-1B","benchmark": "C4","protocol": "B / S = 128/256","metric": "Peak memory","direction": "lower","unit": "GB"},
        {"model": "GPT-2-124M","benchmark": "OpenWebText","protocol": "B / S = 64/1024","metric": "Perplexity","direction": "lower","split": "validation"},
        {"model": "GPT-2-124M","benchmark": "OpenWebText","protocol": "B / S = 64/1024","metric": "Peak memory","direction": "lower","unit": "GB"},
        {"model": "GPT-2-355M","benchmark": "OpenWebText","protocol": "B / S = 32/1024","metric": "Perplexity","direction": "lower","split": "validation"},
        {"model": "GPT-2-355M","benchmark": "OpenWebText","protocol": "B / S = 32/1024","metric": "Peak memory","direction": "lower","unit": "GB"},
    ],
    [
        ({"method": "Baseline","notes": "LLaMA-1B OOM at nominal batch size, PPL reported at half batch size."}, "24.41 21.26 18.77 46.10 15.33 - 62.27 - 55.94 -"),
        ({"method": "GaLore","notes": "LLaMA-1B OOM at nominal batch size, PPL reported at half batch size."}, "25.12 21.08 19.65 45.37 15.64 - 62.15 -0% 55.64 -1%"),
        ({"method": "RSO"}, "25.41 19.57 19.57 40.36 15.72 79.32 22.31 54.79 18.29 46.90"),
        ({"method": "PRAC"}, "24.82 15.65 18.92 32.21 15.41 60.48 19.95 49.68 16.35 44.21"),
    ],

)

table(
    8, "Table 4",
    [
        {"benchmark": "MRPC","metric": "Peak activation memory","unit": "GB","direction": "lower"},
        {"benchmark": "COLA"},
        {"benchmark": "STSB"},
        {"benchmark": "MRPC"},
        {"benchmark": "RTE"},
        {"benchmark": "SST2"},
        {"benchmark": "MNLI"},
        {"benchmark": "QNLI"},
        {"benchmark": "QQP"},
        {"benchmark": "AVG"},
    ],
    [
        ({"method": "Full Fine-Tuning"}, "0.42 62.24 90.92 91.30 79.42 94.57 87.18 92.33 92.28 86.28"),
        ({"method": "RSO (rank=4)"}, "0.29 62.47 90.62 92.25 78.70 94.84 86.67 92.29 90.94 86.10"),
        ({"method": "PRAC (rank=4)"}, "0.26 63.56 90.83 93.28 78.71 94.72 86.60 92.35 90.95 86.38"),
    ],
    metric="GLUE score",
    direction="higher",
    model="RoBERTa",
)

table(
    8, "Table 5",
    [
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"metric": "Peak memory","unit": "GB"},
        {"metric": "Training time","unit": "h"},
    ],
    [
        ({"method": "Baseline","protocol": "Batch size 64"}, "15.34 50.35 156"),
        ({"method": "PRAC","protocol": "Batch size 64"}, "15.42 36.90 179"),
        ({"method": "PRAC","protocol": "Batch size 96"}, "15.39 48.70 117"),
    ],
    model="LLaMA-1B",
    benchmark="C4",
    hardware="4×A800",
    direction="lower",
)

coverage("Extracted Table 3 (p. 8), Table 4 (p. 8), Table 5 (p. 8). Table 3 omits relative memory changes. Estimator diagnostics and the activation footprint breakdown are omitted. Other tables, figures and appendix results remain outside this extraction.")
