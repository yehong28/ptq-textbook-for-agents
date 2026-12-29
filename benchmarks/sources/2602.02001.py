# arXiv | 2602.02001

table(
    6, "Table 1",
    [
        {"model": "TinyLLaMA 1.1B"},
        {"model": "Gemma-2 2B"},
        {"model": "LLaMA-2 7B"},
        {"model": "LLaMA-2 13B"},
        {"model": "LLaMA-3.1 8B"},
        {"model": "LLaMA-3.1 70B"},
    ],
    [
        ({"method": "BF16"}, "13.98 13.08 8.71 7.68 7.55 3.06"),
        ({"method": "w-only","weight_bits": "3","format": "MXINT","effective_bits": "3.25"}, "32.82 41.13 13.33 10.25 18.96 16.46"),
        ({"method": "LQER","weight_bits": "3","format": "MXINT","protocol": "Rank 32"}, "21.95 22.99 14.51 9.18 12.39 6.85"),
        ({"method": "LQER","weight_bits": "3","format": "MXINT","protocol": "Rank 64"}, "20.63 21.37 15.14 9.13 11.90 6.69"),
        ({"method": "LQER + SRR","weight_bits": "3","format": "MXINT","protocol": "Rank 32"}, "21.03±0.05 21.67±0.17 11.22±0.09 9.09±0.00 12.37±0.03 6.71±0.04"),
        ({"method": "LQER + SRR","weight_bits": "3","format": "MXINT","protocol": "Rank 64"}, "20.22±0.09 20.92±0.17 11.03±0.01 8.97±0.00 11.61±0.03 6.63±0.03"),
        ({"method": "QERA-approx","weight_bits": "3","format": "MXINT","protocol": "Rank 32"}, "21.68 23.31 11.15 9.11 12.51 6.77"),
        ({"method": "QERA-approx","weight_bits": "3","format": "MXINT","protocol": "Rank 64"}, "20.52 21.83 10.99 9.04 11.72 6.64"),
        ({"method": "QERA-approx + SRR","weight_bits": "3","format": "MXINT","protocol": "Rank 32"}, "20.53±0.01 22.68±0.13 10.91±0.01 9.05±0.01 12.06±0.00 6.70±0.00"),
        ({"method": "QERA-approx + SRR","weight_bits": "3","format": "MXINT","protocol": "Rank 64"}, "19.39±0.04 19.16±0.15 10.69±0.00 8.92±0.01 11.43±0.01 6.60±0.01"),
        ({"method": "QERA-exact","weight_bits": "3","format": "MXINT","protocol": "Rank 32"}, "20.10 20.10 10.84 9.04 11.37 6.68"),
        ({"method": "QERA-exact","weight_bits": "3","format": "MXINT","protocol": "Rank 64"}, "19.59 19.36 10.68 8.97 11.00 6.55"),
        ({"method": "QERA-exact + SRR","weight_bits": "3","format": "MXINT","protocol": "Rank 32"}, "19.62±0.02 19.33±0.04 10.76±0.00 9.00±0.00 11.24±0.00 6.63±0.01"),
        ({"method": "QERA-exact + SRR","weight_bits": "3","format": "MXINT","protocol": "Rank 64"}, "18.71±0.04 18.30±0.05 10.59±0.00 8.91±0.01 10.78±0.01 6.46±0.00"),
    ],
    benchmark="WikiText2",
    metric="Perplexity",
    direction="lower",
    evaluator="lm-eval",
)

table(
    6, "Table 2",
    [
        {"model": "TinyLLaMA 1.1B"},
        {"model": "Gemma-2 2B"},
        {"model": "LLaMA-2 7B"},
        {"model": "LLaMA-2 13B"},
        {"model": "LLaMA-3.1 8B"},
        {"model": "LLaMA-3.1 70B"},
    ],
    [
        ({"method": "BF16"}, "46.38 59.26 58.90 63.32 67.34 74.83"),
        ({"method": "w-only","weight_bits": "3","format": "MXINT"}, "42.01 45.12 52.50 56.98 51.17 66.02"),
        ({"method": "QERA-exact","weight_bits": "3","format": "MXINT"}, "45.15 52.15 55.28 60.48 59.05 71.08"),
        ({"method": "QERA-exact + SRR","weight_bits": "3","format": "MXINT"}, "46.79 54.38 56.56 61.58 60.79 71.39"),
    ],
    benchmark="Five-task average",
    metric="Accuracy",
    direction="higher",
    shots="0",
    protocol="Rank 64 for low-rank methods",
)

table(
    7, "Table 3",
    [
        {"benchmark": "MNLI","metric": "Accuracy","direction": "higher"},
        {"benchmark": "QNLI","metric": "Accuracy","direction": "higher"},
        {"benchmark": "RTE","metric": "Accuracy","direction": "higher"},
        {"benchmark": "SST","metric": "Accuracy","direction": "higher"},
        {"benchmark": "MRPC","metric": "Accuracy","direction": "higher"},
        {"benchmark": "CoLA","metric": "Matthews correlation"},
        {"benchmark": "QQP","metric": "Accuracy","direction": "higher"},
        {"benchmark": "STSB","metric": "Pearson correlation"},
        {"benchmark": "STSB","metric": "Spearman correlation"},
        {"benchmark": "Avg.","metric": "Score"},
    ],
    [
        ({"method": "Full FT","effective_bits": "16"}, "87.62±0.04 93.03±0.04 76.53±0.36 95.18±0.11 89.95±0.25 61.79±0.43 91.55±0.02 90.28±0.13 90.05±0.14 85.73"),
        ({"method": "LoRA","effective_bits": "16"}, "87.59±0.04 92.68±0.05 72.80±0.21 95.07±0.11 89.79±0.14 61.08±0.54 90.95±0.03 90.09±0.16 89.84±0.15 84.99"),
        ({"method": "QLoRA","effective_bits": "4.25"}, "86.91±0.08 92.29±0.10 66.06±0.63 94.15±0.20 86.76±0.49 56.24±1.32 90.45±0.08 88.95±0.39 88.82±0.41 82.72"),
        ({"method": "LoftQ","effective_bits": "4.25"}, "87.13±0.08 91.63±0.09 64.26±0.36 93.46±0.11 87.75±0.42 59.07±1.20 90.46±0.07 88.95±0.35 88.84±0.34 82.83"),
        ({"method": "QERA","effective_bits": "4.25"}, "87.07±0.07 92.20±0.09 64.98±0.36 94.15±0.11 87.99±0.39 58.55±1.14 90.45±0.07 89.86±0.33 89.68±0.31 83.15"),
        ({"method": "LQ-LoRA","effective_bits": "4.25"}, "85.89±0.09 90.96±0.11 54.15±0.63 92.32±0.20 82.35±0.49 42.60±1.44 88.67±0.09 85.89±0.42 85.73±0.44 77.84"),
        ({"method": "SRR","effective_bits": "4.25"}, "87.15±0.07 92.67±0.08 72.68±0.42 94.27±0.11 89.71±0.46 60.07±1.02 90.49±0.06 90.00±0.30 89.82±0.28 84.62"),
        ({"method": "QLoRA","effective_bits": "3.25"}, "86.14±0.13 90.76±0.17 54.87±0.72 90.83±0.23 78.92±0.72 10.83±2.11 89.91±0.13 86.77±0.59 86.28±0.62 73.60"),
        ({"method": "LoftQ","effective_bits": "3.25"}, "86.38±0.12 90.24±0.15 57.04±0.72 91.63±0.23 81.13±0.74 14.52±1.92 89.27±0.12 86.55±0.56 86.24±0.54 74.58"),
        ({"method": "QERA","effective_bits": "3.25"}, "86.49±0.11 89.46±0.15 57.40±0.72 91.74±0.23 84.56±0.65 28.98±1.82 89.26±0.11 87.90±0.53 87.61±0.55 76.96"),
        ({"method": "LQ-LoRA","effective_bits": "3.25"}, "84.70±0.14 88.74±0.18 54.51±0.96 91.63±0.30 74.75±0.85 24.37±2.30 87.61±0.14 85.16±0.67 85.31±0.64 73.94"),
        ({"method": "SRR","effective_bits": "3.25"}, "86.54±0.10 91.48±0.13 62.82±0.63 93.12±0.23 87.75±0.65 53.17±1.63 90.05±0.11 88.18±0.48 87.82±0.46 81.62"),
        ({"method": "QLoRA","effective_bits": "2.25"}, "75.29±0.25 83.55±0.33 52.71±2.37 87.50±0.50 68.87±2.34 0.00±0.00 87.73±0.25 58.23±1.85 57.90±1.92 64.21"),
        ({"method": "LoftQ","effective_bits": "2.25"}, "80.52±0.23 83.93±0.29 50.18±1.30 89.68±0.46 68.95±1.35 0.00±0.00 87.95±0.23 82.51±1.05 80.17±1.05 67.82"),
        ({"method": "QERA","effective_bits": "2.25"}, "82.41±0.22 86.08±0.28 54.39±1.27 90.94±0.41 74.75±1.30 18.72±3.42 89.46±0.22 84.12±1.00 82.50±0.93 72.51"),
        ({"method": "LQ-LoRA","effective_bits": "2.25"}, "82.07±0.28 85.22±0.35 51.99±1.65 88.72±0.54 68.38±1.61 0.00±0.00 88.20±0.28 77.27±1.26 77.80±1.19 67.76"),
        ({"method": "SRR","effective_bits": "2.25"}, "84.63±0.19 89.82±0.28 58.84±1.08 92.09±0.40 86.27±1.12 39.48±5.00 90.02±0.19 86.46±0.84 86.06±0.89 78.43"),
    ],
    model="RoBERTa-base",
    training="5 epochs",
    direction="higher",
)

table(
    7, "Table 4",
    [
        {"benchmark": "SlimPajama","metric": "Perplexity","direction": "lower","model": "LLaMA-2 7B","training": "1000 steps, rank 8"},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher","model": "LLaMA-2 7B","training": "10 epochs, rank 64"},
        {"benchmark": "SlimPajama","metric": "Perplexity","direction": "lower","model": "LLaMA-3.1 8B","training": "1000 steps, rank 8"},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher","model": "LLaMA-3.1 8B","training": "10 epochs, rank 64"},
    ],
    [
        ({"method": "LoRA","effective_bits": "16"}, "6.27±0.05 35.41±0.30 8.11±0.06 57.24±0.21"),
        ({"method": "QLoRA","effective_bits": "4.25"}, "6.48±0.03 32.21±0.25 8.78±0.04 54.20±0.22"),
        ({"method": "LoftQ","effective_bits": "4.25"}, "6.52±0.06 28.35±0.81 8.88±0.08 54.16±0.49"),
        ({"method": "QERA","effective_bits": "4.25"}, "6.49±0.06 32.13±0.51 8.77±0.09 54.06±0.28"),
        ({"method": "LQ-LoRA","effective_bits": "4.25"}, "6.66±0.08 29.82±0.42 9.59±0.11 48.16±0.56"),
        ({"method": "SRR","effective_bits": "4.25"}, "6.46±0.05 34.18±0.37 8.68±0.05 54.34±0.17"),
        ({"method": "QLoRA","effective_bits": "2.25"}, "11.84±0.20 13.59±1.06 24.46±0.37 20.02±0.84"),
        ({"method": "LoftQ","effective_bits": "2.25"}, "11.74±0.14 14.67±0.88 23.26±0.19 21.53±0.73"),
        ({"method": "QERA","effective_bits": "2.25"}, "10.87±0.09 16.83±0.43 21.94±0.14 25.11±0.59"),
        ({"method": "LQ-LoRA","effective_bits": "2.25"}, "11.46±0.13 15.91±0.57 22.07±0.22 24.16±0.45"),
        ({"method": "SRR","effective_bits": "2.25"}, "10.72±0.12 18.29±0.69 19.62±0.18 26.87±0.61"),
    ],

)

coverage("Extracted Table 1 (p. 6), Table 2 (p. 6), Table 3 (p. 7), Table 4 (p. 7). Reported mean and standard deviation are retained. Table 1 shares BF16 and weight-only scores across ranks. GLUE STSB gives Pearson and Spearman in that order. Later alternative quantizers and gradient projection experiments are excluded. Other tables, figures and appendix results remain outside this extraction.")
