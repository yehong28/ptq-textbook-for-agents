# ICLR | aDeYmEcvv2

table(
    7, "Table 3",
    [
        {"benchmark": "CoLA"},
        {"benchmark": "MNLI"},
        {"benchmark": "MRPC"},
        {"benchmark": "QNLI"},
        {"benchmark": "QQP"},
        {"benchmark": "RTE"},
        {"benchmark": "SST-2"},
        {"benchmark": "STS-B","metric": "Spearman correlation"},
        {"benchmark": "Avg."},
    ],
    [
        ({"method": "Task Arithmetic","format": "Full precision"}, "69.80 57.66 78.43 90.26 83.61 80.51 92.20 77.82 78.79"),
        ({"method": "Task Arithmetic w/ RTN","format": "4-bit"}, "70.18 56.29 78.92 90.04 83.78 81.59 91.17 76.10 78.51"),
        ({"method": "Task Arithmetic w/ GPTQ","format": "4-bit"}, "69.42 55.99 77.70 89.90 83.73 79.42 92.20 77.74 78.26"),
        ({"method": "Task Arithmetic w/ AWQ","format": "4-bit"}, "69.51 61.30 78.43 89.84 82.91 80.51 91.06 76.85 78.80"),
        ({"method": "Task Arithmetic w/ E-PMQ","format": "4-bit"}, "69.80 82.50 79.41 90.43 84.34 82.67 92.78 84.80 83.34"),
        ({"method": "TIES-Merging","format": "Full precision"}, "70.37 65.02 78.68 90.24 83.53 81.59 91.86 78.58 79.98"),
        ({"method": "TIES-Merging w/ RTN","format": "4-bit"}, "70.37 63.57 79.66 89.91 83.56 82.67 91.06 75.42 79.53"),
        ({"method": "TIES-Merging w/ GPTQ","format": "4-bit"}, "69.80 65.87 78.19 89.95 83.20 80.51 91.28 78.45 79.66"),
        ({"method": "TIES-Merging w/ AWQ","format": "4-bit"}, "68.55 68.16 78.43 89.91 82.81 79.78 90.83 76.51 79.37"),
        ({"method": "TIES-Merging w/ E-PMQ","format": "4-bit"}, "69.51 82.48 81.37 90.81 84.30 80.51 93.00 85.84 83.48"),
    ],
    metric="Task score",
    direction="higher",
    unit="%",
    model="FLAN-T5-base",
)

table(
    7, "Table 4",
    [
        {"benchmark": "GSM8K"},
        {"benchmark": "MATH500"},
        {"benchmark": "ARC-C"},
        {"benchmark": "IFEval"},
        {"benchmark": "HumanEval"},
        {"benchmark": "MBPP+"},
        {"benchmark": "Avg."},
    ],
    [
        ({"model": "Llama-3.2-3B-Instruct","method": "Task Arithmetic","format": "Full precision"}, "74.91 43.20 72.70 62.48 53.66 57.94 60.81"),
        ({"model": "Llama-3.2-3B-Instruct","method": "Task Arithmetic w/ AWQ","format": "4-bit"}, "74.45 39.60 72.44 60.63 51.22 56.08 59.07"),
        ({"model": "Llama-3.2-3B-Instruct","method": "Task Arithmetic w/ GPTQ","format": "4-bit"}, "73.77 41.40 70.90 58.78 51.83 55.56 58.71"),
        ({"model": "Llama-3.2-3B-Instruct","method": "Task Arithmetic w/ E-PMQ","format": "4-bit"}, "74.60 44.60 70.99 62.48 51.83 57.14 60.27"),
        ({"model": "Llama-3.1-8B-Instruct","method": "Task Arithmetic","format": "Full precision"}, "85.67 48.20 77.99 50.09 65.24 61.38 64.76"),
        ({"model": "Llama-3.1-8B-Instruct","method": "Task Arithmetic w/ AWQ","format": "4-bit"}, "84.31 48.60 76.62 44.73 58.54 60.85 62.27"),
        ({"model": "Llama-3.1-8B-Instruct","method": "Task Arithmetic w/ GPTQ","format": "4-bit"}, "85.14 47.00 76.45 44.92 58.54 57.94 61.66"),
        ({"model": "Llama-3.1-8B-Instruct","method": "Task Arithmetic w/ E-PMQ","format": "4-bit"}, "84.23 45.80 76.28 48.80 60.98 61.38 62.91"),
    ],
    metric="Task score",
    direction="higher",
    unit="%",
)

coverage("Extracted Table 3 (p. 7), Table 4 (p. 7). Full precision refers to each merged checkpoint. Deltas, CLIP and cost panels are excluded. Other tables, figures and appendix results remain outside this extraction.")
