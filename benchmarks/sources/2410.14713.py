# arXiv | 2410.14713

table(
    4, "Table 1",
    [
        {"benchmark": "Alpaca","training": "Alpaca"},
        {"benchmark": "Unified-Chip2","training": "Unified-Chip2"},
        {"benchmark": "Self-Instruct","training": "Self-Instruct"},
        {"benchmark": "HH-RLHF","training": "HH-RLHF"},
    ],
    [
        ({"method": "QuAILoRA","weight_bits": "4","calibration": "alpaca"}, "6.94 6.04 3.58 8.36"),
        ({"method": "QuAILoRA","weight_bits": "4","calibration": "chip2"}, "6.95 6.04 3.56 8.35"),
        ({"method": "QuAILoRA","weight_bits": "4","calibration": "s-i"}, "6.94 6.04 3.58 8.36"),
        ({"method": "QuAILoRA","weight_bits": "4","calibration": "rlhf"}, "6.95 6.05 3.58 8.35"),
        ({"method": "QLoRA","weight_bits": "4"}, "7.02 6.13 3.65 8.43"),
        ({"method": "QLoRA","weight_bits": "8"}, "6.87 6.01 3.57 8.35"),
    ],
    metric="Perplexity",
    direction="lower",
    model="Six-LLM average",
    split="Validation",
    protocol="Averaged over Pythia-12b, Pythia-410m, Pythia-70m, BLOOM-3b, BLOOM-560m and LLaMA-13b.",
)

table(
    5, "Table 2",
    [
        {"benchmark": "Alpaca, Unified-Chip2, Self-Instruct and HH-RLHF average","metric": "Perplexity","direction": "lower","split": "Validation"},
    ],
    [
        ({"method": "QLoRA","weight_bits": "4","model": "LLaMA-7b"}, "3.51"),
        ({"method": "QuAILoRA","weight_bits": "4","model": "LLaMA-7b","calibration": "Alpaca"}, "3.49"),
        ({"method": "QLoRA","weight_bits": "8","model": "LLaMA-7b"}, "3.49"),
        ({"method": "QuAILoRA","weight_bits": "8","model": "LLaMA-7b","calibration": "Alpaca"}, "3.48"),
        ({"method": "QLoRA","weight_bits": "4","model": "LLaMA-13b"}, "3.33"),
        ({"method": "QuAILoRA","weight_bits": "4","model": "LLaMA-13b","calibration": "Alpaca"}, "3.32"),
        ({"method": "QLoRA","weight_bits": "8","model": "LLaMA-13b"}, "3.32"),
        ({"method": "QuAILoRA","weight_bits": "8","model": "LLaMA-13b","calibration": "Alpaca"}, "3.31"),
        ({"method": "QLoRA","weight_bits": "4","model": "LLaMA-30b"}, "3.30"),
        ({"method": "QuAILoRA","weight_bits": "4","model": "LLaMA-30b","calibration": "Alpaca"}, "3.30"),
        ({"method": "QLoRA","weight_bits": "8","model": "LLaMA-30b"}, "3.31"),
        ({"method": "QuAILoRA","weight_bits": "8","model": "LLaMA-30b","calibration": "Alpaca"}, "2.29"),
        ({"method": "QLoRA","weight_bits": "4","model": "OPT-13b"}, "3.77"),
        ({"method": "QuAILoRA","weight_bits": "4","model": "OPT-13b","calibration": "Alpaca"}, "3.71"),
        ({"method": "QLoRA","weight_bits": "4","model": "OPT-30b"}, "3.66"),
        ({"method": "QuAILoRA","weight_bits": "4","model": "OPT-30b","calibration": "Alpaca"}, "3.60"),
        ({"method": "QLoRA","weight_bits": "4","model": "BLOOM-560m"}, "6.84"),
        ({"method": "QuAILoRA","weight_bits": "4","model": "BLOOM-560m","calibration": "Alpaca"}, "6.73"),
        ({"method": "QLoRA","weight_bits": "8","model": "BLOOM-560m"}, "6.73"),
        ({"method": "QuAILoRA","weight_bits": "8","model": "BLOOM-560m","calibration": "Alpaca"}, "6.76"),
        ({"method": "QLoRA","weight_bits": "4","model": "BLOOM-3b"}, "4.82"),
        ({"method": "QuAILoRA","weight_bits": "4","model": "BLOOM-3b","calibration": "Alpaca"}, "4.75"),
        ({"method": "QLoRA","weight_bits": "8","model": "BLOOM-3b"}, "4.78"),
        ({"method": "QuAILoRA","weight_bits": "8","model": "BLOOM-3b","calibration": "Alpaca"}, "4.76"),
        ({"method": "QLoRA","weight_bits": "4","model": "Pythia-70m"}, "10.98"),
        ({"method": "QuAILoRA","weight_bits": "4","model": "Pythia-70m","calibration": "Alpaca"}, "10.80"),
        ({"method": "QLoRA","weight_bits": "8","model": "Pythia-70m"}, "10.72"),
        ({"method": "QuAILoRA","weight_bits": "8","model": "Pythia-70m","calibration": "Alpaca"}, "10.69"),
        ({"method": "QLoRA","weight_bits": "4","model": "Pythia-410m"}, "6.73"),
        ({"method": "QuAILoRA","weight_bits": "4","model": "Pythia-410m","calibration": "Alpaca"}, "6.67"),
        ({"method": "QLoRA","weight_bits": "8","model": "Pythia-410m"}, "6.57"),
        ({"method": "QuAILoRA","weight_bits": "8","model": "Pythia-410m","calibration": "Alpaca"}, "6.54"),
        ({"method": "QLoRA","weight_bits": "4","model": "Pythia-12b"}, "5.14"),
        ({"method": "QuAILoRA","weight_bits": "4","model": "Pythia-12b","calibration": "Alpaca"}, "5.11"),
        ({"method": "QLoRA","weight_bits": "8","model": "Pythia-12b"}, "5.09"),
        ({"method": "QuAILoRA","weight_bits": "8","model": "Pythia-12b","calibration": "Alpaca"}, "5.08"),
    ],

)

table(
    6, "Table 3",
    [
        {"benchmark": "Seven-task average","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "QLoRA","weight_bits": "4","model": "LLaMA-7b"}, "62.1"),
        ({"method": "QuAILoRA","weight_bits": "4","model": "LLaMA-7b"}, "62.8"),
        ({"method": "QLoRA","weight_bits": "8","model": "LLaMA-7b"}, "63.0"),
        ({"method": "QuAILoRA","weight_bits": "8","model": "LLaMA-7b"}, "63.1"),
        ({"method": "QLoRA","weight_bits": "4","model": "LLaMA-13b"}, "65.4"),
        ({"method": "QuAILoRA","weight_bits": "4","model": "LLaMA-13b"}, "65.8"),
        ({"method": "QLoRA","weight_bits": "8","model": "LLaMA-13b"}, "65.8"),
        ({"method": "QuAILoRA","weight_bits": "8","model": "LLaMA-13b"}, "65.7"),
    ],
    training="Alpaca, one epoch",
    evaluator="EleutherAI LM Evaluation Harness",
    protocol="ARC-C, ARC-E, BoolQ, HellaSwag, OpenBookQA, PIQA and WinoGrande",
)

table(
    6, "Table 3",
    [
        {"benchmark": "Seven-task average","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "QLoRA","weight_bits": "4","model": "LLaMA-7b"}, "63.2"),
        ({"method": "QuAILoRA","weight_bits": "4","model": "LLaMA-7b"}, "63.9"),
        ({"method": "QLoRA","weight_bits": "8","model": "LLaMA-7b"}, "63.8"),
        ({"method": "QuAILoRA","weight_bits": "8","model": "LLaMA-7b"}, "63.9"),
        ({"method": "QLoRA","weight_bits": "4","model": "LLaMA-13b"}, "66.7"),
        ({"method": "QuAILoRA","weight_bits": "4","model": "LLaMA-13b"}, "67.0"),
        ({"method": "QLoRA","weight_bits": "8","model": "LLaMA-13b"}, "67.2"),
        ({"method": "QuAILoRA","weight_bits": "8","model": "LLaMA-13b"}, "67.1"),
    ],
    training="SlimOrca, 10,000-example subset",
    evaluator="EleutherAI LM Evaluation Harness",
    protocol="ARC-C, ARC-E, BoolQ, HellaSwag, OpenBookQA, PIQA and WinoGrande",
)

coverage("Extracted Table 1 (p. 4), Table 2 (p. 5), Table 3 (p. 6). The averages are transcribed as reported. Derived gap-closure panels and appendix task breakdowns are omitted. Other tables, figures and appendix results remain outside this extraction.")
