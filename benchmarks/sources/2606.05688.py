# Value-and-Structure Alignment for Routing-Consistent Quantization of Mixture-of-Experts Models
solar = "Solar-Open-100B"
nemo = "Nemotron-3-Nano-30B-A3B"
ppl = dict(benchmark="WikiText-2",metric="perplexity",direction="lower")
cols = [ppl,dict(benchmark="MMLU-Pro, GPQA-Diamond and GSM-8K", protocol="Generation-based extraction, greedy decoding"),
    dict(benchmark="ARC-C, ARC-E, BoolQ, HellaSwag, MMLU, PIQA, TruthfulQA and WinoGrande", protocol="Likelihood-based multiple choice")]
table(5,"Table 2",cols,[
    (dict(method="Unquantized"), "6.06 73.62 76.92"),
    (dict(method="AutoRound",weight_bits="4",activation_bits="16"), "7.12 72.19 76.44"),
    (dict(method="TopK-MSE",weight_bits="4",activation_bits="16"), "6.87 71.66 76.72"),
    (dict(method="VSRAQ",weight_bits="4",activation_bits="16"), "6.81 73.22 76.76"),
],model=solar,metric="average score",direction="higher",evaluator="lm-evaluation-harness v0.4.11", notes="W4A16 panel.")
table(5,"Table 3",cols,[
    (dict(method="Unquantized"), "6.06 73.62 76.92"),
    (dict(method="AutoRound",format="NVFP4"), "7.22 61.78 75.59"),
    (dict(method="TopK-MSE",format="NVFP4"), "7.10 63.86 75.21"),
    (dict(method="VSRAQ",format="NVFP4"), "6.90 64.43 75.63"),
],model=solar,metric="average score",direction="higher",evaluator="lm-evaluation-harness v0.4.11", notes="NVFP4 panel.")
table(6,"Table 4",cols,[
    (dict(method="Unquantized"), "10.36 73.64 70.33"),
    (dict(method="AutoRound",format="NVFP4"), "10.79 69.10 69.96"),
    (dict(method="TopK-MSE",format="NVFP4"), "10.78 69.47 69.59"),
    (dict(method="VSRAQ",format="NVFP4"), "10.70 70.92 70.18"),
],model=nemo,metric="average score",direction="higher",evaluator="lm-evaluation-harness v0.4.11", notes="NVFP4 panel.")
table(6,"Table 5",[dict(model=solar,protocol="W4A16 panel"),dict(model=solar,protocol="NVFP4 panel"),
        dict(model=nemo,protocol="NVFP4 panel")],[
    (dict(method="Unquantized"), "6.06 6.06 10.36"),
    (dict(method="AutoRound"), "7.12 7.22 10.79"),
    (dict(method="+ TopK-MSE"), "6.87 7.10 10.78"),
    (dict(method="+ Sigmoid"), "6.72 6.98 10.79"),
    (dict(method="+ Structure"), "6.81 6.90 10.70"),
],notes="Cumulative additions.",**ppl)
coverage("Tables 2–5 including the ablation across three model and format combinations. Table 1 lists configurations. Scores are category averages.")
