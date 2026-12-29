# Q330 | QLoRA: Efficient Finetuning of Quantized LLMs

table(
    6, "Table 2",
    [
        {"benchmark": "Pile Common Crawl","metric": "Mean perplexity","direction": "lower"},
    ],
    [
        ({"method": "Int4"}, "34.34"),
        ({"method": "Float4 (E2M1)"}, "31.07"),
        ({"method": "Float4 (E3M0)"}, "29.48"),
        ({"method": "NFloat4 + DQ"}, "27.41"),
    ],
    model="OPT, BLOOM, LLaMA and Pythia (125M to 13B, Table 2 caption)",
)

table(
    6, "Table 3",
    [
        {"training": "Alpaca","model": "LLaMA 7B"},
        {"training": "FLAN v2","model": "LLaMA 7B"},
        {"training": "Alpaca","model": "LLaMA 13B"},
        {"training": "FLAN v2","model": "LLaMA 13B"},
        {"training": "Alpaca","model": "LLaMA 33B"},
        {"training": "FLAN v2","model": "LLaMA 33B"},
        {"training": "Alpaca","model": "LLaMA 65B"},
        {"training": "FLAN v2","model": "LLaMA 65B"},
        {"model": "LLaMA 7B–65B","training": "Alpaca and FLAN v2","metric": "Mean 5-shot MMLU accuracy"},
    ],
    [
        ({"method": "LoRA","format": "BFloat16"}, "38.4 45.6 47.2 50.6 57.7 60.5 61.8 62.5 53.0"),
        ({"method": "QLoRA","format": "Float4"}, "37.2 44.0 47.3 50.0 55.9 58.5 61.3 63.3 52.2"),
        ({"method": "QLoRA","format": "NFloat4 + DQ"}, "39.0 44.5 47.5 50.7 57.3 59.2 61.8 63.9 53.1"),
    ],
    benchmark="MMLU",
    metric="Accuracy",
    direction="higher",
    shots="5",
    split="test",
)

coverage("Extracted Table 2 (p. 6), Table 3 (p. 6). Data type and fine-tuning comparisons on p. 6. Chat preference and later task tables remain untranscribed. Other tables, figures and appendix results remain outside this extraction.")
