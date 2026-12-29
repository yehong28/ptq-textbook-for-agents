# Differentiable Product Quantization for End-to-End Embedding Compression
table(7,"Table 7",[dict(benchmark="Embedding table",metric="Compression ratio",unit="×")] +
    [dict(benchmark=b,metric=m) for b in ["SQuAD 1.1","SQuAD 2.0"] for m in ["First score","Second score"]] +
    [dict(benchmark=b,metric="score") for b in ["CoLA","MNLI","MRPC","XNLI"]],[
    (dict(method="Full"), ["1.0","90.1± 0.1","83.1± 0.3","78.8±0.6","75.5±0.6","80.6±0.7","84.3±0.1","85.9±0.5","53.5±0.4"]),
    (dict(method="DPQ-SX"), "37.0 90.0±0.1 83.0±0.2 78.7±0.5 75.4±0.5 80.2±0.6 83.7±0.2 85.1±0.6 53.4±0.1"),
],model="BERT-base",direction="higher",notes="The two SQuAD scores are printed as a pair without metric labels.")
table(7,"Table 8",[dict(metric="BLEU"),dict(metric="Compression ratio",unit="×")],[
    (dict(method="Full"), "38.8 1"),
    (dict(method="PQ (K=128, D=64)"), "28.9 31.9"),
    (dict(method="PQ (K=32, D=128)"), "35.4 25.0"),
    (dict(method="PQ (K=128, D=128)"), "35.7 17.0"),
    (dict(method="PQ (K=32, D=256)"), "36.9 12.6"),
    (dict(method="PQ (K=128, D=256)"), "37.8 8.8"),
    (dict(method="DPQ-VQ (K=32, D=128)"), "38.7 17.0"),
    (dict(method="DPQ-SX (K=32, D=128)"), "38.8 17.0"),
],model="Transformer",benchmark="WMT19 En-De",direction="higher")
coverage("BERT and translation results in Tables 7–8. Earlier embedding comparisons and plots omitted.")
