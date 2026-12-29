# Q161  Unveiling the Potential of Quantization with MXFP4: Strategies for Quantization Error Reduction

table(8, "Table 3", [
    {"benchmark":"MMLU-Pro","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-C","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-E","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Six tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"BF16","format":"BF16"}, "44.22 83.18 80.07 78.61 55.29 81.82 70.53"),
    ({"method":"MXFP4-OCP","format":"MXFP4-OCP"}, "32.50 65.37 74.41 71.19 47.61 76.43 61.25"),
    ({"method":"MX+","format":"MX+"}, "34.96 69.74 74.88 71.51 47.18 77.36 62.61"),
    ({"method":"MXFP4-16","format":"MXFP4-16"}, "31.34 62.49 74.02 72.14 47.70 75.63 60.55"),
    ({"method":"MXFP4-16-OAS","format":"MXFP4-16-OAS"}, "35.02 69.50 75.99 71.27 50.68 77.90 63.39"),
    ({"method":"MXFP4-MBS-S","format":"MXFP4-MBS-S"}, "37.98 74.37 77.16 73.16 52.22 79.76 65.77"),
    ({"method":"MXFP4-MBS-H","format":"MXFP4-MBS-H"}, "37.35 78.52 77.32 74.98 51.54 79.29 66.50"),
    ({"method":"NVFP4","format":"NVFP4"}, "38.83 77.12 78.66 75.69 52.05 79.76 67.02"),
],
    model="Llama3.1-8B-Instruct")

table(8, "Table 4", [
    {"benchmark":"MMLU-Pro","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-C","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-E","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Six tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"BF16","format":"BF16"}, "63.14 90.38 76.51 70.56 56.91 83.33 73.47"),
    ({"method":"MXFP4-OCP","format":"MXFP4-OCP"}, "43.78 83.83 70.98 67.01 50.77 76.64 65.50"),
    ({"method":"MX+","format":"MX+"}, "51.8 86.29 72.27 68.03 49.91 77.61 67.65"),
    ({"method":"MXFP4-16","format":"MXFP4-16"}, "49.58 83.12 71.17 68.9 48.89 79.25 66.82"),
    ({"method":"MXFP4-16-OAS","format":"MXFP4-16-OAS"}, "57.85 87.52 73.14 68.03 52.56 79.17 69.71"),
    ({"method":"MXFP4-MBS-S","format":"MXFP4-MBS-S"}, "58.81 87.84 73.66 68.98 52.39 81.31 70.50"),
    ({"method":"MXFP4-MBS-H","format":"MXFP4-MBS-H"}, "59.3 87.92 74.12 70.01 52.65 81.06 70.84"),
    ({"method":"NVFP4","format":"NVFP4"}, "60.94 88.78 74.66 68.43 55.03 81.06 71.48"),
],
    model="Qwen3-8B")

table(8, "Table 5", [
    {"benchmark":"MMLU-Pro","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"BF16","format":"BF16"}, "83.19 95.98"),
    ({"method":"MXFP4-OCP","format":"MXFP4-OCP"}, "72.52 95.91"),
    ({"method":"MX+","format":"MX+"}, "79.85 96.13"),
    ({"method":"MXFP4-16","format":"MXFP4-16"}, "76.29 96.66"),
    ({"method":"MXFP4-16-OAS","format":"MXFP4-16-OAS"}, "75.36 96.29"),
    ({"method":"MXFP4-MBS-S","format":"MXFP4-MBS-S"}, "82.37 96.82"),
    ({"method":"MXFP4-MBS-H","format":"MXFP4-MBS-H"}, "82.06 96.89"),
    ({"method":"NVFP4","format":"NVFP4"}, "82.69 96.36"),
],
    model="DeepSeek-R1")

coverage("Tables 3–5 include all published formats, the BF16 baseline and downstream task results. Hardware comparisons, figures and appendix results are excluded.")
