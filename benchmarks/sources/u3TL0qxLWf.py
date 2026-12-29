# SeedLM: Compressing LLM Weights into Seeds of Pseudo-Random Generators
models = ["Llama 2 7B", "Llama 2 13B", "Llama 2 70B", "Llama 3 8B", "Llama 3 70B"]
table(8, "Table 2", [dict(model=m) for m in models], [
    (dict(method="Baseline", weight_bits="16"), "5.5 4.9 3.3 6.1 2.9"),
    (dict(method="SeedLM", weight_bits="4"), "5.7 5.1 3.5 7.0 3.8"),
    (dict(method="OmniQuant", weight_bits="4"), "6.1 5.2 3.7 inf inf"),
    (dict(method="AWQ", weight_bits="4"), "5.8 5.1 3.5 7.1 4.7"),
    (dict(method="SeedLM", weight_bits="3"), "6.6 5.8 4.0 10.1 5.7"),
    (dict(method="OmniQuant", weight_bits="3"), "inf 10.7 7.5 inf inf"),
    (dict(method="AWQ", weight_bits="3"), "15.6 6.5 4.4 11.8 11.6"),
], benchmark="WikiText-2", metric="perplexity", direction="lower", protocol="166 test windows of 2048 tokens", notes="The authors display perplexities above 100 as inf.")
table(9, "Table 3", [dict(benchmark=b) for b in ("ARC-Easy","ARC-Challenge","HellaSwag","WinoGrande","BoolQ","Mean")], [
    (dict(model=models[0], method="Baseline", weight_bits="16"), "74.58 46.33 75.98 69.06 77.74 68.74"),
    (dict(model=models[0], method="SeedLM", weight_bits="4"), "73.23 44.54 74.45 68.43 77.19 67.57"),
    (dict(model=models[0], method="AWQ", weight_bits="4"), "70.58 43.94 74.96 68.75 78.29 67.30"),
    (dict(model=models[0], method="OmniQuant", weight_bits="4"), "70.71 43.52 74.20 68.27 73.64 66.07"),
    (dict(model=models[0], method="SeedLM", weight_bits="3"), "69.87 41.21 70.72 66.30 74.28 64.48"),
    (dict(model=models[0], method="AWQ", weight_bits="3"), "53.37 33.62 56.66 61.09 57.58 52.46"),
    (dict(model=models[0], method="OmniQuant", weight_bits="3"), "35.69 25.77 35.48 52.88 42.48 38.46"),
    (dict(model=models[1], method="Baseline", weight_bits="16"), "77.44 48.98 79.38 72.22 80.55 71.71"),
    (dict(model=models[1], method="SeedLM", weight_bits="4"), "76.98 49.83 78.54 72.77 79.20 71.46"),
    (dict(model=models[1], method="AWQ", weight_bits="4"), "77.44 49.32 78.57 71.90 78.47 71.14"),
    (dict(model=models[1], method="OmniQuant", weight_bits="4"), "76.18 47.95 78.10 72.14 81.77 71.23"),
    (dict(model=models[1], method="SeedLM", weight_bits="3"), "72.85 45.39 74.50 71.35 78.81 68.58"),
    (dict(model=models[1], method="AWQ", weight_bits="3"), "70.58 45.14 72.72 64.96 72.45 65.17"),
    (dict(model=models[1], method="OmniQuant", weight_bits="3"), "55.85 34.47 59.54 53.04 63.39 53.26"),
    (dict(model=models[2], method="Baseline", weight_bits="16"), "80.98 57.25 83.81 77.98 83.70 76.74"),
    (dict(model=models[2], method="SeedLM", weight_bits="4"), "81.14 56.40 82.97 76.72 82.26 75.90"),
    (dict(model=models[2], method="AWQ", weight_bits="4"), "80.98 56.66 83.24 77.19 83.27 76.27"),
    (dict(model=models[2], method="OmniQuant", weight_bits="4"), "79.59 55.97 82.67 76.80 83.43 75.69"),
    (dict(model=models[2], method="SeedLM", weight_bits="3"), "79.00 53.84 80.51 76.80 79.02 73.83"),
    (dict(model=models[2], method="AWQ", weight_bits="3"), "80.26 55.80 80.50 73.01 80.00 73.91"),
    (dict(model=models[2], method="OmniQuant", weight_bits="3"), "63.59 39.51 68.24 62.04 65.23 59.72"),
    (dict(model=models[3], method="Baseline", weight_bits="16"), "76.81 52.73 76.97 72.93 81.87 72.26"),
    (dict(model=models[3], method="SeedLM", weight_bits="4"), "76.52 49.74 76.61 72.93 80.76 71.31"),
    (dict(model=models[3], method="AWQ", weight_bits="4"), "74.49 51.54 78.03 73.09 80.40 71.51"),
    (dict(model=models[3], method="OmniQuant", weight_bits="4"), "73.95 47.78 73.42 69.69 71.99 67.37"),
    (dict(model=models[3], method="SeedLM", weight_bits="3"), "67.21 41.55 68.34 69.22 67.61 62.79"),
    (dict(model=models[3], method="AWQ", weight_bits="3"), "64.90 40.19 68.40 65.04 74.62 62.63"),
    (dict(model=models[3], method="OmniQuant", weight_bits="3"), "30.26 22.53 28.96 49.33 48.47 35.91"),
    (dict(model=models[4], method="Baseline", weight_bits="16"), "85.23 64.33 84.07 77.66 86.27 79.51"),
    (dict(model=models[4], method="SeedLM", weight_bits="4"), "83.80 59.30 83.84 77.74 85.60 78.06"),
    (dict(model=models[4], method="AWQ", weight_bits="4"), "80.98 57.94 82.84 60.54 79.39 72.34"),
    (dict(model=models[4], method="OmniQuant", weight_bits="4"), "25.13 26.54 26.36 51.38 37.83 33.45"),
    (dict(model=models[4], method="SeedLM", weight_bits="3"), "78.45 52.22 80.77 77.35 84.59 74.68"),
    (dict(model=models[4], method="AWQ", weight_bits="3"), "65.87 45.14 70.76 55.88 69.08 61.35"),
    (dict(model=models[4], method="OmniQuant", weight_bits="3"), "25.21 25.94 26.15 49.64 37.83 32.95"),
], metric="accuracy", shots="0", direction="higher")

hw = dict(hardware="AMD Virtex7 FPGA XC7V585T-3", model="Matrix-vector multiplier", benchmark="FPGA implementation")
fp = dict(method="Reference", weight_bits="16")
seed = dict(method="SeedLM", weight_bits="4")
table(10, "Table 4", [dict(metric=m) for m in ("LUTs","FFs","BRAMs","DSPs")], [
    (dict(fp, protocol="Total"), "20800 10164 10.5 32"),
    (dict(seed, protocol="Total"), "120105 73666 154.5 128"),
    (dict(fp, protocol="MAC Block"), "9902 3118 0 32"),
    (dict(seed, protocol="MAC Block"), "42174 12594 0 128"),
    (dict(fp, protocol="LSFR Decompress"), "0 0 0 0"),
    (dict(seed, protocol="LSFR Decompress"), "67034 45407 144 0"),
    (dict(fp, protocol="PreMAC Fix2Float"), "0 0 0 0"),
    (dict(seed, protocol="PreMAC Fix2Float"), "12292 13448 0 0"),
], **hw)
table(10, "Table 5", [dict(protocol="Matrix " + s) for s in ("512 × 512","1024 × 1024","2048 × 2048")], [
    (fp, "8593 34201 136559"),
    (seed, "2341 8723 34331"),
    (dict(seed, metric="speedup", direction="higher", unit="×"), "3.67 3.92 3.98"),
], metric="execution time", unit="cycles", direction="lower", **hw)
coverage("Main Tables 2–5. Table 4 uses printed totals. Table 1 configurations, plots and appendix excluded.")
