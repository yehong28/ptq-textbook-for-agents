# Highly Efficient and Effective LLMs with Multi-Boolean Architectures
ppl = [dict(benchmark=b, metric="perplexity", direction="lower") for b in ("WikiText2", "C4")]
acc = [dict(benchmark=b, metric="accuracy", direction="higher", shots="0") for b in ("BoolQ", "PIQA", "HellaSwag", "WinoGrande", "ARC-e", "ARC-c", "Average")]
fp = dict(method="FP16", weight_bits="16")
table(8, "Table 2", ppl + acc, [
    (fp, "14.62 14.72 57.82 72.42 53.70 59.51 50.97 29.52 53.99"),
    (dict(method="PB-LLM", weight_bits="1.7"), "272.83 175.42 62.17 54.24 27.25 50.27 27.98 23.72 40.94"),
    (dict(method="BiLLM", weight_bits="1.11"), "69.45 63.92 61.92 59.52 33.81 49.32 34.38 22.35 43.55"),
    (dict(method="OneBit", weight_bits="1"), "20.36 20.76 57.85 66.53 39.21 54.61 42.80 23.97 47.50"),
    (dict(method="MoS", weight_bits="1"), "18.45 18.83 60.34 68.66 41.99 53.99 44.87 26.19 49.34"),
    (dict(method="OPTQ", weight_bits="2"), "9.5e3 3.8e3 39.60 52.07 25.57 49.33 26.68 23.63 35.15"),
    (dict(method="LLM-QAT", weight_bits="2"), "4.9e3 2.1e3 37.83 50.05 25.72 49.72 25.76 25.09 34.07"),
    (dict(method="OmniQuant", weight_bits="2"), "42.43 55.64 56.45 60.94 33.39 51.85 38.76 23.38 44.13"),
    (dict(method="MBOK", weight_bits="2×1"), "16.13 16.61 58.53 70.67 48.11 56.75 48.19 27.90 51.69"),
], model="OPT-1.3B")
table(8, "Table 2", ppl + acc, [
    (fp, "5.68 7.08 73.21 77.42 72.99 66.85 52.53 41.38 64.06"),
    (dict(method="PB-LLM", weight_bits="1.7"), "198.37 157.35 60.51 53.53 27.23 49.17 27.48 26.02 40.66"),
    (dict(method="BiLLM", weight_bits="1.11"), "41.66 48.15 62.23 58.65 34.64 51.14 33.08 25.68 44.24"),
    (dict(method="OneBit", weight_bits="1"), "8.48 10.49 62.50 70.40 54.03 55.32 41.07 30.88 52.36"),
    (dict(method="MoS", weight_bits="1"), "7.97 9.72 64.59 71.82 58.18 58.88 42.09 31.31 54.48"),
    (dict(method="OPTQ", weight_bits="2"), "1.9e3 7.8e2 43.79 49.95 25.63 49.41 25.84 27.47 37.02"),
    (dict(method="LLM-QAT", weight_bits="2"), "7.1e2 3.0e2 37.83 50.87 24.76 51.78 26.26 25.51 36.17"),
    (dict(method="OmniQuant", weight_bits="2"), "15.34 26.21 58.69 62.79 43.68 52.96 41.54 29.35 48.17"),
    (dict(method="MBOK", weight_bits="2×1"), "6.83 8.53 69.20 74.32 64.80 60.30 49.05 34.90 58.76"),
], model="LLaMA-7B")
table(8, "Table 2", ppl + acc, [
    (fp, "5.09 6.61 68.47 79.05 76.24 70.17 59.85 44.54 66.39"),
    (dict(method="PB-LLM", weight_bits="1.7"), "35.83 39.79 62.17 58.70 33.97 52.17 31.86 23.63 43.75"),
    (dict(method="BiLLM", weight_bits="1.11"), "14.56 16.67 62.53 68.17 52.24 59.43 41.91 29.94 52.37"),
    (dict(method="OneBit", weight_bits="1"), "7.65 9.56 63.30 71.98 60.61 59.43 42.85 32.42 55.10"),
    (dict(method="MoS", weight_bits="1"), "7.16 8.81 63.82 73.88 64.05 60.93 44.28 33.11 56.68"),
    (dict(method="OPTQ", weight_bits="2"), "3.2e3 9.9e2 42.39 50.00 25.27 50.67 26.14 27.39 36.98"),
    (dict(method="LLM-QAT", weight_bits="2"), "1.8e3 1.2e3 37.83 50.33 25.40 51.62 27.02 26.87 36.51"),
    (dict(method="OmniQuant", weight_bits="2"), "13.43 19.33 62.20 68.99 54.16 53.83 45.50 30.38 52.51"),
    (dict(method="MBOK", weight_bits="2×1"), "6.17 7.88 68.10 76.33 69.88 64.17 52.34 37.88 61.45"),
], model="LLaMA-13B")
table(9, "Table 3", [dict(c, model="OPT-" + s) for c in ppl for s in ("125M","350M","1.3B","2.7B","6.7B")], [
    (fp, "27.65 22.00 14.63 12.47 10.86 26.56 22.59 16.07 14.34 12.71"),
    (dict(method="RTN", weight_bits="3"), "1.3e3 64.57 1.3e4 1.6e4 5.8e3 834 55.49 5.2e3 1.1e4 5.3e3"),
    (dict(method="OPTQ", weight_bits="3"), "53.85 33.79 20.97 16.88 14.86 42.41 31.33 21.63 18.17 17.14"),
    (dict(method="MBOK", weight_bits="3×1"), "29.10 23.12 15.30 13.09 11.03 28.62 22.10 15.68 14.00 12.33"),
])
layers = [dict(benchmark="Linear layer", protocol="Weight size " + s) for s in ("5120 × 5120", "5120 × 13824", "13824 × 5120")]
table(10, "Table 4", layers, [
    (fp, "0.16540 0.42830 0.43411"),
    (dict(method="QuIP#"), "0.62260 0.62836 0.62840"),
    (dict(method="QTIP"), "1.96368 5.23681 5.21193"),
    (dict(method="MBOK"), "0.05074 0.05098 0.04987"),
], metric="latency", direction="lower", unit="ms", model="LLaMA-13B")
table(10, "Table 4", layers, [
    (dict(method="QuIP#"), "0.27 0.68 0.69"),
    (dict(method="QTIP"), "0.08 0.09 0.08"),
    (dict(method="MBOK"), "3.25 8.40 8.70"),
], metric="speedup vs FP16", direction="higher", unit="×", model="LLaMA-13B")
coverage("Main Tables 2–4 with full precision and Boolean kernels. Method descriptors, figure comparisons and appendix excluded.")
