# Q391 | LoQT: Low-Rank Adapters for Quantized Pretraining

table(
    6, "Table 1",
    [
        {"model": "LLaMA2-style 60M","training": "1.1B tokens"},
        {"model": "LLaMA2-style 130M","training": "2.2B tokens"},
        {"model": "LLaMA2-style 350M","training": "6.4B tokens"},
        {"model": "LLaMA2-style 1B","training": "13.1B tokens"},
    ],
    [
        ({"method": "Full"}, "33.32±0.22 24.51±0.03 18.87±0.18 15.56"),
        ({"method": "LoQT (Ours)"}, "33.98±0.15 24.57±0.01 19.12±0.01 15.55"),
        ({"method": "LoQT-nq (No quant.)"}, "33.55±0.03 24.37±0.02 18.85±0.01 15.20"),
        ({"method": "GaLore"}, "34.15±0.24 24.81±0.04 19.47±0.01 15.64"),
        ({"method": "LoRA"}, "34.99 33.92 25.58 19.21"),
        ({"method": "ReLoRA"}, "37.04 29.37 29.08 18.33"),
    ],
    benchmark="C4",
    metric="Perplexity",
    direction="lower",
    split="validation",
)

table(
    6, "Table 2",
    [
        {"benchmark": "GLUE MNLI","metric": "Acc"},
        {"benchmark": "GLUE QNLI","metric": "Acc"},
        {"benchmark": "GLUE RTE","metric": "Acc"},
        {"benchmark": "GLUE SST","metric": "Acc"},
        {"benchmark": "GLUE MRPC","metric": "f1"},
        {"benchmark": "GLUE CoLA","metric": "Matt"},
        {"benchmark": "GLUE QQP","metric": "f1"},
        {"benchmark": "GLUE STSB","metric": "PCorr"},
        {"benchmark": "GLUE Average","metric": "Average"},
    ],
    [
        ({"method": "LoQT-nq","protocol": "Rank 32"}, "90.0±0.10 94.2±0.06 84.8±0.75 95.9±0.06 94.1±0.25 72.5±0.41 90.0±0.06 91.5±0.07 89.1"),
        ({"method": "LoQT","protocol": "Rank 32"}, "90.0±0.09 94.3±0.04 84.1±0.91 95.5±0.10 94.4±0.20 70.5±0.35 89.2±0.02 91.5±0.13 88.7"),
        ({"method": "LoRA","protocol": "Rank 32"}, "89.9±0.03 94.0±0.09 83.6±0.12 95.7±0.15 93.5±0.26 69.3±0.47 89.8±0.11 90.7±0.22 88.3"),
        ({"method": "LoftQ","protocol": "Rank 32"}, "90.4±0.09 93.2±0.02 83.8±0.63 95.6±0.07 93.2±0.14 71.1±0.28 89.6±0.12 91.0±0.09 88.4"),
        ({"method": "GaLore","protocol": "Rank 32"}, "90.3±0.07 94.0±0.04 83.7±0.79 95.6±0.07 93.4±0.38 70.7±0.24 89.8±0.05 90.6±0.01 88.5"),
    ],
    model="DeBERTaV3-base",
    split="development",
    direction="higher",
)

table(
    7, "Table 3",
    [
        {"model": "LLaMA-2-7B"},
        {"model": "LLaMA-2-13B"},
    ],
    [
        ({"method": "LoRA","format": "16 bit"}, "41.7±0.3 51.3±0.86"),
        ({"method": "QLoRA","format": "4 bit"}, "41.9±0.2 51.6±0.29"),
        ({"method": "LoftQ","format": "4 bit"}, "41.9±0.9 51.3±0.96"),
        ({"method": "ApiQ","format": "4 bit"}, "42.1±0.5 52.4±0.46"),
        ({"method": "LoQT","format": "4 bit"}, "42.6±0.4 52.9±0.12"),
    ],
    benchmark="GSM8K",
    metric="Accuracy",
    direction="higher",
    split="test",
)

table(
    7, "Table 4",
    [
        {"benchmark": "Icelandic text dataset [10]","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "No training"}, "4.90"),
        ({"method": "Full"}, "3.79"),
        ({"method": "GaLore"}, "3.96"),
        ({"method": "LoQT-nq"}, "3.61"),
        ({"method": "LoQT"}, "3.63"),
    ],
    model="Llama-7B",
    split="test",
)

coverage("Extracted Table 1 (p. 6), Table 2 (p. 6), Table 3 (p. 7), Table 4 (p. 7). Table 1 includes starred results from GaLore. Pretraining memory estimates and throughput are omitted. Other tables, figures and appendix results remain outside this extraction.")
