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
        ({"method": "Full"}, "33.32 24.51 18.87 15.56"),
        ({"method": "LoQT (Ours)"}, "33.98 24.57 19.12 15.55"),
        ({"method": "LoQT-nq (No quant.)"}, "33.55 24.37 18.85 15.20"),
        ({"method": "GaLore"}, "34.15 24.81 19.47 15.64"),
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
        ({"method": "LoQT-nq","protocol": "Rank 32"}, "90.0 94.2 84.8 95.9 94.1 72.5 90.0 91.5 89.1"),
        ({"method": "LoQT","protocol": "Rank 32"}, "90.0 94.3 84.1 95.5 94.4 70.5 89.2 91.5 88.7"),
        ({"method": "LoRA","protocol": "Rank 32"}, "89.9 94.0 83.6 95.7 93.5 69.3 89.8 90.7 88.3"),
        ({"method": "LoftQ","protocol": "Rank 32"}, "90.4 93.2 83.8 95.6 93.2 71.1 89.6 91.0 88.4"),
        ({"method": "GaLore","protocol": "Rank 32"}, "90.3 94.0 83.7 95.6 93.4 70.7 89.8 90.6 88.5"),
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
        ({"method": "LoRA","format": "16 bit"}, "41.7 51.3"),
        ({"method": "QLoRA","format": "4 bit"}, "41.9 51.6"),
        ({"method": "LoftQ","format": "4 bit"}, "41.9 51.3"),
        ({"method": "ApiQ","format": "4 bit"}, "42.1 52.4"),
        ({"method": "LoQT","format": "4 bit"}, "42.6 52.9"),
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

coverage("Extracted Table 1 (p. 6), Table 2 (p. 6), Table 3 (p. 7), Table 4 (p. 7). Central scores only. Table 1 includes starred results from GaLore. Standard errors, pretraining memory estimates and throughput are omitted. Other tables, figures and appendix results remain outside this extraction.")
