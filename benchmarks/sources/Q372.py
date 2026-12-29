# Q372 | Efficient Multi-task LLM Quantization and Serving for Multiple LoRA Adapters

table(
    7, "Table 2",
    [
        {"benchmark": "trans-fr","metric": "S_BLEU"},
        {"benchmark": "trans-cs","metric": "S_BLEU"},
        {"benchmark": "trans-id","metric": "S_BLEU"},
        {"benchmark": "trans-nl","metric": "S_BLEU"},
        {"benchmark": "trans-da","metric": "S_BLEU"},
        {"benchmark": "trans-sw","metric": "S_BLEU"},
        {"benchmark": "QTsum","metric": "ROUGE-1"},
        {"benchmark": "xlsum","metric": "ROUGE-1"},
        {"benchmark": "tiny-codes","metric": "ROUGE-1"},
        {"benchmark": "GSM8k","metric": "Acc","unit": "%"},
        {"benchmark": "med-qa","metric": "Acc","unit": "%"},
        {"benchmark": "malicious","metric": "Acc","unit": "%"},
    ],
    [
        ({"method": "Unquantized"}, "34.45 31.89 33.94 30.94 35.04 31.14 49.38 41.28 31.72 32.14 80.9 37.44"),
        ({"method": "MLGPTQ","format": "4-bit"}, "34.05 31.16 33.63 30.73 34.39 31.20 49.02 40.96 30.85 31.62 76.7 36.44"),
        ({"method": "GPTQtweaked","format": "4-bit"}, "33.91 28.95 32.88 30.48 33.47 28.94 48.23 39.77 29.25 31.51 74.81 35.05"),
        ({"method": "AWQtweaked","format": "4-bit"}, "33.88 29.45 33.01 29.99 33.34 30.11 47.96 40.12 30.23 30.51 75.42 35.68"),
        ({"method": "RTN","format": "4-bit"}, "33.79 29.64 32.96 30.33 33.96 30.46 47.54 40.27 30.63 31.01 76.15 33.78"),
        ({"method": "GPTQ","format": "4-bit"}, "34.07 31.19 33.79 30.86 34.57 31.08 49.26 40.89 30.92 31.35 76.7 36.25"),
        ({"method": "AWQ","format": "4-bit"}, "34.17 31.19 33.72 30.69 34.21 31.07 49.04 41.10 31.03 31.45 75.42 36.18"),
        ({"method": "MLGPTQ","format": "3-bit"}, "31.72 26.93 30.11 27.97 30.77 28.06 47 39.07 27.62 28.74 54.84 31.90"),
        ({"method": "GPTQtweaked","format": "3-bit"}, "31.3 25.89 28.18 23.54 24.09 21.12 45.99 38.32 23.80 28.30 54.02 30.93"),
        ({"method": "AWQtweaked","format": "3-bit"}, "31.57 26.45 25.13 24.46 26.77 19.79 45.13 37.62 21.83 28.24 53.66 31.03"),
        ({"method": "RTN","format": "3-bit"}, "26.02 0.03 0.03 0.06 0.05 0.05 0.9 0.10 0.34 26.38 51.3 31.4"),
        ({"method": "GPTQ","format": "3-bit"}, "30.83 26.19 31.88 28.21 32.93 29.75 47.22 39.53 26.12 28.16 56.03 31.26"),
        ({"method": "AWQ","format": "3-bit"}, "31.23 25.35 30.35 28.65 31.23 28.77 47.13 39.23 27.16 28.63 53.66 31.77"),
    ],
    model="LLaMA2 (size not specified in Table 2)",
    split="test",
    direction="higher",
    protocol="Task-specific fine-tuned checkpoints, Appendix C.2",
)

coverage("Extracted Table 2 (p. 7). The model section identifies the LLaMA2 family. Table 2 gives no per-task size. Standard deviations in parentheses and separate serving tests are omitted. Other tables, figures and appendix results remain outside this extraction.")
