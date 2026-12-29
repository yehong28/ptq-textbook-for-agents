# FlexRound: Learnable Rounding based on Element-wise Division for Post-Training Quantization
image = [dict(model=model, metric=metric) for model in ["ResNet-18","ResNet-50","MobileNetV2"]
         for metric in ["top-1 accuracy","top-5 accuracy"]]
vision = dict(benchmark="ImageNet", direction="higher", unit="%")
table(6, "Table 1", image, [
    (dict(method="Full-precision", notes="s1 N/A, S2 N/A, s3 and s4 N/A"), "71.00 89.97 76.63 93.04 72.62 90.67"),
    (dict(method="B + AdaQuant", weight_bits="4", notes="s1 Learnable, S2 N/A, s3 and s4 N/A"), "67.50 87.75 72.79 90.77 15.17 32.89"),
    (dict(method="B + AdaRound", weight_bits="4", notes="s1 Fixed, S2 N/A, s3 and s4 N/A"), "70.18 89.38 75.86 92.62 69.46 88.85"),
    (dict(method="B + FlexRound (Ours)", weight_bits="4", notes="s1 Learnable, S2 O, s3 and s4 O"), "70.28 89.44 75.95 92.68 70.82 89.67"),
    (dict(method="B + FlexRound Ablation Study 1", weight_bits="4", notes="s1 Fixed, S2 O, s3 and s4 O"), "70.09 89.43 75.88 92.61 69.47 88.85"),
    (dict(method="B + FlexRound Ablation Study 2", weight_bits="4", notes="s1 Learnable, S2 O, s3 and s4 X"), "70.22 89.45 75.92 92.63 70.51 89.49"),
], **vision)
table(7, "Table 2", image, [
    (dict(method="Full-precision", weight_bits="32", activation_bits="32"), "71.00 89.97 76.63 93.04 72.62 90.67"),
    (dict(method="B + AdaQuant", weight_bits="4", activation_bits="32"), "67.50 87.75 72.79 90.77 15.17 32.89"),
    (dict(method="B + AdaRound", weight_bits="4", activation_bits="32"), "70.18 89.38 75.86 92.62 69.46 88.85"),
    (dict(method="B + FlexRound (Ours)", weight_bits="4", activation_bits="32"), "70.28 89.44 75.95 92.68 70.82 89.67"),
    (dict(method="B + AdaQuant", weight_bits="3", activation_bits="32"), "57.09 80.82 52.13 75.22 0.20 0.79"),
    (dict(method="B + AdaRound", weight_bits="3", activation_bits="32"), "68.79 88.62 74.31 91.81 62.51 84.52"),
    (dict(method="B + FlexRound (Ours)", weight_bits="3", activation_bits="32"), "68.65 88.54 74.38 91.81 66.87 87.56"),
    (dict(method="B + AdaQuant", weight_bits="2", activation_bits="32"), "0.23 0.92 0.10 0.50 0.10 0.50"),
    (dict(method="B + AdaRound", weight_bits="2", activation_bits="32"), "61.99 84.81 48.47 77.09 39.57 66.18"),
    (dict(method="B + FlexRound (Ours)", weight_bits="2", activation_bits="32"), "62.57 84.84 63.67 85.72 46.04 72.48"),
], **vision)
table(7, "Table 3", image, [
    (dict(method="Full-precision", weight_bits="32", activation_bits="32"), "71.00 89.97 76.63 93.04 72.62 90.67"),
    (dict(method="B + AdaRound", weight_bits="4", activation_bits="4"), "69.18 88.85 74.44 91.80 61.05 83.30"),
    (dict(method="B + FlexRound (Ours)", weight_bits="4", activation_bits="4"), "69.32 88.83 74.56 91.87 63.74 85.01"),
    (dict(method="Q + AdaRound", weight_bits="4", activation_bits="4"), "69.20 88.96 74.90 92.15 65.42 86.23"),
    (dict(method="Q + FlexRound (Ours)", weight_bits="4", activation_bits="4"), "69.26 88.81 75.08 92.20 66.66 87.21"),
    (dict(method="B + AdaRound", weight_bits="3", activation_bits="3"), "64.83 86.12 67.01 87.28 3.74 11.54"),
    (dict(method="B + FlexRound (Ours)", weight_bits="3", activation_bits="3"), "64.99 85.93 68.29 87.89 25.43 48.28"),
    (dict(method="Q + AdaRound", weight_bits="3", activation_bits="3"), "65.71 86.96 70.49 89.93 39.86 66.00"),
    (dict(method="Q + FlexRound (Ours)", weight_bits="3", activation_bits="3"), "65.43 86.60 70.74 89.78 51.49 76.90"),
], **vision)

def nlp(method, llama=False):
    if method.startswith("Q+"):
        return dict(method=method, weight_bits="8", activation_bits="8",
                    format="Asymmetric per-channel W, per-tensor A" if llama else "Asymmetric per-tensor W and A",
                    notes="QDrop setup for attention and feed-forward sub-layers")
    return dict(method=method)

neo = ["GPT-Neo-125M","GPT-Neo-1.3B","GPT-Neo-2.7B"]
glue = ["BERT-Base", "BERT-Large"] + neo
table(8, "Table 4", [dict(model=m,split=s) for m in glue for s in ["matched","mismatched"]], [
    (nlp("Full-precision"), "84.49 85.20 86.05 85.98 79.11 79.63 85.12 86.04 86.36 87.02"),
    (nlp("Q+AdaRound"), "83.69 84.61 85.75 85.86 72.67 74.11 84.90 85.82 86.33 86.75"),
    (nlp("Q+FlexRound (Ours)"), "84.53 84.98 85.93 85.99 72.94 74.24 85.56 86.14 86.41 86.89"),
], benchmark="MNLI", metric="accuracy", direction="higher")
table(8, "Table 4", [dict(model=m,metric=s) for m in glue for s in ["F1","accuracy"]], [
    (nlp("Full-precision"), "88.06 91.08 88.66 91.59 85.20 88.99 88.26 91.28 88.62 91.50"),
    (nlp("Q+AdaRound"), "87.65 90.58 87.48 90.62 72.97 79.35 87.98 91.04 88.38 91.27"),
    (nlp("Q+FlexRound (Ours)"), "87.81 90.83 88.38 91.31 73.75 80.65 88.27 91.18 88.60 91.39"),
], benchmark="QQP", direction="higher")
table(8, "Table 4", [dict(model=m) for m in glue], [
    (nlp("Full-precision"), "85.05 85.54 80.15 85.05 87.99"),
    (nlp("Q+AdaRound"), "81.62 82.35 75.25 84.80 85.78"),
    (nlp("Q+FlexRound (Ours)"), "84.07 84.31 75.49 85.05 86.76"),
], benchmark="MRPC", metric="accuracy", direction="higher")

models = [dict(model=m) for m in neo+["OPT-125M","OPT-1.3B","OPT-2.7B"]]
ppl = dict(metric="perplexity", direction="lower")
table(8, "Table 5", models, [
    (nlp("Full-precision"), "21.96 12.09 10.78 19.85 11.52 10.27"),
    (nlp("Q+AdaRound"), "30.52 12.47 14.09 27.96 12.66 10.97"),
    (nlp("Q+FlexRound (Ours)"), "24.30 12.37 12.43 21.43 12.02 10.63"),
], benchmark="WikiText2", **ppl)
table(8, "Table 5", models, [
    (nlp("Full-precision"), "24.20 16.09 14.70 16.50 11.62 10.80"),
    (nlp("Q+AdaRound"), "31.40 16.63 19.80 20.28 13.00 12.02"),
    (nlp("Q+FlexRound (Ours)"), "26.03 16.32 16.87 17.68 12.22 11.29"),
], benchmark="PTB", **ppl)
web = [dict(split="test, "+s) for s in ["unseen","seen","all"]]
bleu = dict(benchmark="WebNLG", metric="BLEU", direction="higher", training="LoRA fine-tuning")
table(8, "Table 6", web, [
    (nlp("Full-precision (LoRA)"), "47.16 62.31 55.43"),
    (nlp("Q+AdaRound"), "45.70 60.92 54.05"),
    (nlp("Q+FlexRound (Ours)"), "46.85 61.83 55.06"),
], model="GPT-2 M", **bleu)
table(8, "Table 6", web, [
    (nlp("Full-precision (LoRA)"), "48.06 64.39 56.97"),
    (nlp("Q+AdaRound"), "48.09 63.98 56.75"),
    (nlp("Q+FlexRound (Ours)"), "48.42 64.47 57.16"),
], model="GPT-2 L", **bleu)
tasks = [dict(benchmark=b, metric="accuracy", direction="higher", unit="%", shots="0")
         for b in "BoolQ PIQA HellaSwag WinoGrande ARC-e ARC-c OBQA".split()]
table(9, "Table 7", tasks+[dict(benchmark="WikiText2", **ppl)], [
    (nlp("Half-precision", llama=True), "68.38 80.09 79.21 72.93 58.92 45.48 42.00 6.35"),
    (nlp("Q+AdaRound", llama=True), "64.86 74.65 68.64 57.93 49.28 36.95 41.00 10.39"),
    (nlp("Q+FlexRound (Ours)", llama=True), "69.08 79.16 77.43 72.53 56.61 44.97 44.00 6.82"),
], model="LLaMA-33B")
coverage("All main-body Tables 1–7. The B and Q prefixes denote BRECQ and QDrop. Paired cells split into separate top-k, MNLI split and QQP metric fields. Table 7 has seven accuracy columns plus perplexity. Appendix results and figures excluded.")
