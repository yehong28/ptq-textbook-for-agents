# hheFYjOsWO  Published as a conference paper at ICLR 2025

table(8, "Table 2", [
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-e","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-c","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"BoolQ","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Winogrande","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MathQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Eight zero-shot benchmarks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"Original","effective_bits":"16.00"}, "85.20 84.01 57.17 85.35 81.48 75.93 39.29 67.88 71.29"),
    ({"method":"Uni","effective_bits":"3.00"}, "82.10 78.58 55.80 82.94 79.28 74.19 39.26 60.58 69.09"),
    ({"method":"Uni","effective_bits":"2.00"}, "61.98 47.20 25.71 62.39 41.91 53.22 22.79 30.36 42.67"),
    ({"method":"BSP","effective_bits":"2.54"}, "68.23 54.97 28.38 68.16 55.61 62.19 24.07 27.74 49.07"),
    ({"method":"Hessian","effective_bits":"2.54"}, "80.21 76.38 51.20 81.11 78.05 72.97 35.27 56.21 67.18"),
    ({"method":"Hessian","effective_bits":"2.05"}, "75.32 67.26 45.01 70.29 71.90 69.11 31.07 40.85 58.85"),
    ({"method":"Hessian","effective_bits":"1.57"}, "65.26 52.12 21.84 68.21 52.91 50.32 24.99 31.58 45.91"),
    ({"method":"PMQ","effective_bits":"2.54"}, "80.52 77.10 51.28 82.54 79.03 73.95 39.18 56.37 67.50"),
    ({"method":"PMQ","effective_bits":"2.42"}, "80.36 75.76 50.17 80.00 78.13 73.09 34.97 53.22 65.71"),
    ({"method":"PMQ","effective_bits":"2.30"}, "83.11 73.59 47.78 80.83 76.48 73.14 33.84 52.54 64.91"),
    ({"method":"PMQ","effective_bits":"2.20"}, "79.05 73.70 47.87 74.56 76.63 72.77 34.24 47.73 63.29"),
    ({"method":"PMQ","effective_bits":"2.05"}, "79.16 73.06 48.38 80.58 74.95 71.27 31.79 46.80 63.25"),
    ({"method":"PMQ","effective_bits":"1.94"}, "76.88 68.48 45.48 75.23 72.05 72.61 31.16 40.93 60.35"),
    ({"method":"PMQ","effective_bits":"1.81"}, "76.93 66.67 43.60 75.50 70.50 69.85 28.68 40.71 59.06"),
    ({"method":"PMQ","effective_bits":"1.69"}, "75.41 64.14 40.61 68.96 67.01 68.03 28.04 37.14 56.17"),
    ({"method":"PMQ","effective_bits":"1.57"}, "72.42 62.46 37.88 73.55 63.17 66.38 26.80 32.25 54.49"),
],
    model="Mixtral 8 × 7b",
    shots="0")

coverage("Table 2 covers the original model, uniform GPTQ, BSP, Hessian and PMQ across all reported bit budgets. Printed loss deltas, later allocation comparisons and offloading ablations are omitted.")
