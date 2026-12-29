# Understanding Int4 Quantization for Language Models: Latency Speedup, Composability, and Failure Cases
def quality(bert,bart,gpt):
    return [dict(model=bert, benchmark="MNLI", metric="accuracy", split="validation "+s)
            for s in ["matched","mismatched"]] + [
        dict(model=bert,benchmark="QQP",metric=m) for m in ["F1","accuracy"]
    ] + [dict(model=bart,benchmark=b,metric=m) for b,metrics in rouge for m in metrics] + [
        dict(model=gpt,benchmark=b,metric="perplexity",direction="lower")
        for b in ["PTB","WIKI-2","WIKI-103"]]

rouge = [("CNNDailyMail", ["R1","R2","RLsum"]), ("XSUM", ["R1","R2","RL"])]
ref = dict(method="FP32 (teacher)", weight_bits="32", activation_bits="32")
sym = dict(method="W4A4 (symmetric)", weight_bits="4", activation_bits="4", format="Symmetric")
asym = dict(method="W4A4 (asymmetric)", weight_bits="4", activation_bits="4", format="Asymmetric")
table(4, "Table 1", quality("BERT-base (110M)","BART-base (140M)","GPT2-base (117M)"), [
    (ref, "84.20 84.67 87.83 90.95 45.62 22.85 42.87 42.18 19.44 34.36 19.31 21.02 17.46"),
    (sym, "84.31 84.48 88.11 91.14 44.63 21.42 41.92 41.54 18.61 33.69 22.17 27.28 21.75"),
    (asym, "84.29 84.65 88.17 91.19 44.83 21.67 42.08 41.53 18.56 33.62 21.72 25.99 21.54"),
], split="validation", direction="higher")
table(4, "Table 1", quality("BERT-large (345M)","BART-large (406M)","GPT2-medium (355M)"), [
    (ref, "86.65 85.91 88.08 91.07 44.82 21.67 41.80 45.42 22.37 37.29 15.92 15.92 12.75"),
    (sym, "86.25 86.20 88.30 91.17 45.12 21.73 42.31 44.39 21.28 36.33 17.69 19.51 14.57"),
    (asym, "86.49 86.28 88.35 91.24 45.20 21.85 42.40 44.91 21.74 36.79 17.32 18.74 14.23"),
], split="validation", direction="higher")
table(8, "Table 2", [dict(split=s) for s in ["matched","mismatched"]], [
    (ref, "84.9 85.6"),
    (dict(method="Q only", training="Epoch 3"), "84.8 85.2"),
    (dict(method="P+Q, 50% sparsity", training="Epoch 21"), "84.56 85.04"),
    (dict(method="P+Q, 75% sparsity", training="Epoch 21"), "84.11 83.99"),
], model="BERT-base", weight_bits="4", activation_bits="4", benchmark="MNLI", metric="accuracy", direction="higher")
table(9, "Table 3", [dict(benchmark=b,metric=m) for b,metrics in rouge for m in metrics], [
    (dict(protocol="6 encoder, 6 decoder layers, caption reference"), "44.83 21.67 42.08 41.53 18.56 33.62"),
    (dict(protocol="6 encoder, 3 decoder layers"), "44.23 21.07 41.58 40.61 17.83 32.90"),
    (dict(protocol="5 encoder, 4 decoder layers"), "44.15 21.02 41.45 40.30 17.53 32.61"),
    (dict(protocol="4 encoder, 5 decoder layers"), "43.96 20.9 41.26 40.18 17.47 32.43"),
    (dict(protocol="6 encoder, 1 decoder layers"), "42.48 19.83 40.13 38.23 16.45 31.49"),
    (dict(protocol="5 encoder, 2 decoder layers"), "43.55 20.56 40.99 39.52 17.03 31.98"),
    (dict(protocol="4 encoder, 3 decoder layers"), "43.48 20.38 40.85 39.43 16.89 31.80"),
    (dict(protocol="3 encoder, 1 decoder layers"), "41.26 18.58 38.93 35.88 14.71 29.34"),
    (dict(protocol="2 encoder, 2 decoder layers"), "41.83 18.82 39.20 36.09 14.39 29.01"),
    (dict(protocol="1 encoder, 3 decoder layers"), "41.40 18.39 38.68 34.69 13.22 27.64"),
], model="BART-base", method="W4A4", weight_bits="4", activation_bits="4", direction="higher")
coverage("All main-body Tables 1–3 with separate metrics for paired or triple scores. Table 3 uses the Table 1 ROUGE order and includes the full-depth caption reference. Figures and appendices excluded.")
