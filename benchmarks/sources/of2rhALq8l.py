# AffineQuant: Affine Transformation Quantization for Large Language Models
ppl = dict(metric="perplexity", direction="lower")
fp = dict(method="FP16", weight_bits="16", activation_bits="16", group_size=None)
table(7, "Table 1", [dict(model="OPT-" + m) for m in "125M 1.3B 2.7B 6.7B 13B 30B".split()], [
    (fp, "27.65 14.63 12.47 10.86 10.12 9.56"),
    (dict(method="RTN", weight_bits="3"), "1.2e3 1.3e4 1.6e4 6.5e3 4.6e3 1.5e3"),
    (dict(method="GPTQ", weight_bits="3"), "53.05 21.17 16.83 15.09 11.73 10.30"),
    (dict(method="AWQ", weight_bits="3"), "69.43 28.01 263.10 15.13 20.09 35.74"),
    (dict(method="OmniQuant", weight_bits="3"), "35.66 16.68 13.80 11.65 10.87 10.00"),
    (dict(method="AffineQuant", weight_bits="3"), "30.56 15.94 13.15 11.44 10.76 9.98"),
    (dict(method="RTN", weight_bits="3", group_size="128"), "51.22 119.00 297.98 23.54 46.03 18.80"),
    (dict(method="GPTQ", weight_bits="3", group_size="128"), "39.24 16.47 13.69 11.65 10.35 9.73"),
    (dict(method="AWQ", weight_bits="3", group_size="128"), "36.74 16.32 13.58 11.41 10.68 9.85"),
    (dict(method="OmniQuant", weight_bits="3", group_size="128"), "32.25 15.72 13.18 11.27 10.47 9.79"),
    (dict(method="AffineQuant", weight_bits="3", group_size="128"), "30.21 15.61 12.98 11.18 10.51 9.81"),
    (dict(method="RTN", weight_bits="4"), "37.28 48.17 16.92 12.10 11.32 10.97"),
    (dict(method="GPTQ", weight_bits="4"), "31.43 15.56 12.82 11.41 10.31 9.63"),
    (dict(method="AWQ", weight_bits="4"), "32.28 15.49 12.93 11.30 10.39 9.77"),
    (dict(method="OmniQuant", weight_bits="4"), "29.45 15.04 12.76 11.03 10.30 9.65"),
    (dict(method="AffineQuant", weight_bits="4"), "28.39 14.92 12.64 10.96 10.26 9.65"),
    (dict(method="RTN", weight_bits="4", group_size="128"), "30.47 15.29 13.02 11.15 10.30 9.94"),
    (dict(method="GPTQ", weight_bits="4", group_size="128"), "29.81 14.89 12.52 10.93 10.17 9.58"),
    (dict(method="AWQ", weight_bits="4", group_size="128"), "29.15 14.94 12.74 10.93 10.21 9.59"),
    (dict(method="OmniQuant", weight_bits="4", group_size="128"), "28.86 14.88 12.65 10.96 10.20 9.62"),
    (dict(method="AffineQuant", weight_bits="4", group_size="128"), "28.33 14.79 12.58 10.92 10.19 9.62"),
], activation_bits="16", benchmark="WikiText2", **ppl)
w4 = dict(weight_bits="4", activation_bits="4")
table(7, "Table 2", [dict(benchmark=b) for b in "PIQA ARC-e WinoGrande BoolQ ARC-c HellaSwag Avg.".split()], [
    (dict(fp, model="LLaMA-7B"), "77.47 52.48 67.07 73.08 41.46 73.00 64.09"),
    (dict(method="OmniQuant", model="LLaMA-7B"), "66.15 45.20 53.43 63.51 31.14 56.44 52.65"),
    (dict(method="AffineQuant", model="LLaMA-7B"), "69.37 42.55 55.33 63.73 31.91 57.65 53.42"),
    (dict(fp, model="LLaMA-13B"), "79.10 59.89 70.31 68.01 44.45 76.21 66.33"),
    (dict(method="OmniQuant", model="LLaMA-13B"), "69.69 47.39 55.80 62.84 33.10 58.96 54.37"),
    (dict(method="AffineQuant", model="LLaMA-13B"), "66.32 43.90 54.70 64.10 29.61 56.88 52.58"),
    (dict(fp, model="LLaMA-30B"), "80.08 58.92 72.53 68.44 45.47 79.21 67.44"),
    (dict(method="OmniQuant", model="LLaMA-30B"), "71.21 49.45 59.19 65.33 34.47 64.65 56.63"),
    (dict(method="AffineQuant", model="LLaMA-30B"), "70.84 49.41 58.64 70.12 37.12 65.53 58.61"),
], metric="accuracy", shots="0", direction="higher", **w4)

models = [dict(model="LLaMA-" + m) for m in ("1-7B","1-13B","1-30B","2-7B","2-13B")]
table(8, "Table 3", models, [
    (fp, "5.68 5.09 4.10 5.47 4.88"),
    (dict(method="SmoothQuant"), "25.25 40.05 192.40 83.12 35.88"),
    (dict(method="OmniQuant"), "11.26 10.87 10.33 14.26 12.30"),
    (dict(method="AffineQuant"), "10.28 10.32 9.35 12.69 11.45"),
], benchmark="WikiText2", **w4, **ppl)
table(8, "Table 3", models, [
    (fp, "7.08 6.61 5.98 6.97 6.46"),
    (dict(method="SmoothQuant"), "32.32 47.18 122.38 77.27 43.19"),
    (dict(method="OmniQuant"), "14.51 13.78 12.49 18.02 14.55"),
    (dict(method="AffineQuant"), "13.64 13.44 11.58 15.76 13.97"),
], benchmark="C4", **w4, **ppl)

variants = [fp] + [dict(method="AffineQuant", protocol="α=" + a) for a in "1e0 1e−1 1e−2 1e−3 1e−4 1e−5 1e−6 1e−7 1e−8".split()]
table(9, "Table 5", variants, [
    (dict(model="OPT-125M", benchmark="WikiText2", group_size="128"), "27.65 42.08 45.32 65.77 76.03 76.78 76.00 76.48 76.55 76.46"),
    (dict(model="OPT-125M", benchmark="PTB", group_size="128"), "32.54 63.60 68.29 114.41 135.72 125.38 124.12 132.36 132.45 113.75"),
    (dict(model="OPT-125M", benchmark="C4", group_size="128"), "24.60 45.80 50.84 70.44 79.60 81.48 79.72 79.67 80.70 79.54"),
    (dict(model="LLaMA-7B", benchmark="WikiText2"), "5.68 NaN NaN 9.53 10.63 10.90 10.99 10.72 11.63 11.67"),
    (dict(model="LLaMA-7B", benchmark="C4"), "7.08 NaN NaN 14.89 14.62 15.31 15.22 14.78 16.66 17.33"),
], weight_bits="2", activation_bits="16", **ppl)
table(9, "Table 6", [dict(benchmark=b) for b in ("WikiText2","PTB","C4")], [
    (fp, "27.65 32.54 24.60"),
    (dict(method="With Gradual"), "32.10 39.85 29.97"),
    (dict(method="Without Gradual"), "53.52 90.47 62.17"),
], model="OPT-125M", weight_bits="3", activation_bits="16", **ppl)
table(9, "Table 6", [dict(benchmark=b) for b in ("WikiText2","C4")], [
    (fp, "5.68 7.08"),
    (dict(method="With Gradual"), "9.53 14.89"),
    (dict(method="Without Gradual"), "NaN NaN"),
], model="LLaMA-7B", weight_bits="2", activation_bits="16", **ppl)
coverage("Main Tables 1–3 and 5–6, including nonfinite results. Precision and runtime study in Table 4 and appendix excluded.")
