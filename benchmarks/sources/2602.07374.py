# arXiv | 2602.07374

table(
    4, "TABLE III",
    [
        {"benchmark": "TinyStories","metric": "Perplexity","direction": "lower","split": "Train"},
        {"benchmark": "TinyStories","metric": "Perplexity","direction": "lower","split": "Validation"},
    ],
    [
        ({"method": "FP32 TernaryLM (primary baseline)","model": "FP32 TernaryLM 132M","format": "FP32"}, "8.1 28.25"),
        ({"method": "TernaryLM (1.58-bit, Ours)","model": "TernaryLM 132M","format": "1.58-bit","notes": "58.42 is from the 15-epoch run. The ±0.17 is a cross-seed standard deviation from five-epoch runs, seeds 42 and 123."}, "55.7 58.42±0.17"),
        ({"method": "GPT-2 Small","model": "GPT-2 Small 124M","format": "FP32"}, "- 52.31"),
        ({"method": "TinyLLaMA-100M","model": "TinyLLaMA-100M 100M","format": "FP16"}, "- 54.12"),
        ({"method": "TinyStories-33M","model": "TinyStories-33M 33M","format": "FP16"}, "- 62.40"),
    ],

)

table(
    5, "TABLE IV",
    [
        {"benchmark": "MRPC","metric": "F1"},
        {"benchmark": "SST-2","metric": "Accuracy","direction": "higher"},
        {"benchmark": "CoLA","metric": "MCC"},
        {"benchmark": "GLUE average","metric": "Score"},
    ],
    [
        ({"method": "TernaryLM (1.58-bit, Ours)","model": "TernaryLM","training": "12.9M tokens"}, "82.47 88.92 47.23 72.87"),
        ({"method": "DistilBERT†","model": "DistilBERT","training": "3.3B tokens"}, "82.31 91.12 51.32 74.92"),
        ({"method": "TinyBERT†","model": "TinyBERT","training": "3.3B tokens"}, "80.45 89.67 48.91 73.01"),
        ({"method": "BERT-Base†‡","model": "BERT-Base","training": "3.3B tokens"}, "84.98 92.43 56.78 78.06"),
    ],
    direction="higher",
    protocol="Frozen backbone",
)

coverage("Extracted TABLE III (p. 4), TABLE IV (p. 5). GLUE comparisons differ in pretraining data as well as precision. Table III attaches a shorter-run standard deviation to its main-run score. Hardware and ablation tables are excluded. Other tables, figures and appendix results remain outside this extraction.")
