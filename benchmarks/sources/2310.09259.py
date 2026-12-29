# 2310.09259  QUIK: TOWARDS END-TO-END 4-BIT INFERENCE

table(6, "Table 1", [
    {"model":"OPT-6.7B"},
    {"model":"OPT-13B"},
    {"model":"OPT-30B"},
    {"model":"OPT-66B"},
], [
    ({"method":"Baseline"}, "10.86 10.13 9.56 9.34"),
    ({"method":"SmoothQuant","format":"4-bit"}, "1.8e4 7.4e3 1.2e4 2.2e5"),
    ({"method":"RPTQ","format":"4-bit"}, "17.83 17.83 11.50 11.16"),
    ({"method":"OmniQuant","format":"4-bit"}, "12.24 11.65 10.60 10.29"),
    ({"method":"QUIK (ours)","format":"4-bit"}, "11.18 10.78 10.08 9.66"),
],
    benchmark="WikiText2",
    metric="Perplexity",
    direction="lower")

table(6, "Table 2", [
    {"model":"LLaMA-2-7B"},
    {"model":"LLaMA-2-13B"},
    {"model":"LLaMA-2-70B"},
    {"model":"Falcon-7B"},
    {"model":"Falcon-40B"},
    {"model":"Falcon-180B"},
], [
    ({"method":"Baseline"}, "5.47 4.88 3.20 6.59 5.23 3.30"),
    ({"method":"SmoothQuant","format":"4-bit"}, "83.12 35.88 - - - -"),
    ({"method":"OmniQuant","format":"4-bit"}, "14.26 12.30 - - - -"),
    ({"method":"QUIK-4B","format":"4-bit","mixed_precision":"8-bit down-projection or FC2, FP16 outliers"}, "5.84 5.28 3.74 6.90 5.46 3.61"),
],
    benchmark="WikiText2",
    metric="Perplexity",
    direction="lower")

table(7, "Table 4", [
    {"model":"OPT-30B"},
    {"model":"OPT-66B"},
    {"model":"LLaMA-2-13B"},
    {"model":"LLaMA-2-70B"},
    {"model":"Falcon-40B"},
    {"model":"Falcon-180B"},
], [
    ({"method":"FP16"}, "9.56 9.34 4.88 3.20 5.23 3.30"),
    ({"method":"SmoothQuant","format":"8-bit"}, "9.59 9.80 4.94 3.48 5.26 3.30"),
    ({"method":"QUIK-8B","format":"8-bit"}, "9.51 9.29 4.89 3.33 5.23 3.31"),
],
    benchmark="WikiText2",
    metric="Perplexity",
    direction="lower")

table(7, "Table 3", [
    {"benchmark":"Arc Challenge","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Arc Easy","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Five tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"model":"OPT-30B","method":"FP16"}, "38.05 65.36 72.28 78.13 68.43 64.45"),
    ({"model":"OPT-30B","method":"QUIK-4B"}, "36.69 64.39 70.84 77.75 67.01 63.34"),
    ({"model":"OPT-66B","method":"FP16"}, "40.02 67.26 74.87 79.82 68.82 66.16"),
    ({"model":"OPT-66B","method":"QUIK-4B"}, "38.82 64.73 73.68 79.43 68.82 65.10"),
    ({"model":"LLaMA2-13B","method":"FP16"}, "48.98 77.44 79.38 80.52 72.22 71.70"),
    ({"model":"LLaMA2-13B","method":"QUIK-4B"}, "48.04 74.92 78.36 79.22 71.90 70.49"),
    ({"model":"LLaMA2-70B","method":"FP16"}, "57.34 80.98 83.81 82.75 77.98 76.57"),
    ({"model":"LLaMA2-70B","method":"QUIK-4B"}, "56.14 79.00 81.57 81.56 76.56 74.97"),
],
    shots="0",
    evaluator="LM Evaluation Harness, default parameters")

coverage("Tables 1–4 include WikiText2 perplexities and all zero-shot accuracy rows. The 8-bit WikiText2 panel follows the surrounding perplexity discussion. Outlier ablations, sparsity and hardware results are excluded.")
