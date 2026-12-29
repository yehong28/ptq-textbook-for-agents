# 18UVn4y0SO  Under review as a conference paper at ICLR 2027

table(7, "Table 2", [
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU-Pro","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GPQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K-Platinum","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MGSM","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Six benchmarks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"BF16"}, "55.56 25.85 36.12 28.16 51.61 39.53 39.47"),
    ({"method":"MXFP4-OCP (with Had, SR)"}, "34.67 15.92 30.90 20.45 26.55 20.44 24.82"),
    ({"method":"NVFP4 (with Had, SR)"}, "50.41 23.73 35.04 26.69 44.33 35.60 35.97"),
    ({"method":"MXFP4-MARS"}, "52.48 24.68 35.10 26.53 45.16 34.95 36.48"),
],
    model="7B dense Transformer, Llama 3-style",
    checkpoint="640B pretraining tokens")

coverage("Table 2 includes six downstream accuracies and the reported average for all configurations. Relative deltas, loss gaps and training plots are excluded.")
