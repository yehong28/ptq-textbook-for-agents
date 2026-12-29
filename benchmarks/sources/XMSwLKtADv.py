# ICLR | XMSwLKtADv

table(
    5, "Table 1",
    [
        {"benchmark": "Eight-task mean","metric": "Accuracy","unit": "%","direction": "higher","protocol": "Ordering"},
        {"benchmark": "Eight-task mean","metric": "Accuracy","unit": "%","direction": "higher","protocol": "Sampling"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","protocol": "Ordering"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","protocol": "Sampling"},
    ],
    [
        ({"calibration": "WikiText-2, 128 sequences"}, "62.90±0.58 63.28±0.87 8.162±0.025 8.151±0.026"),
        ({"calibration": "WikiText-2, 256 sequences"}, "62.86±0.40 63.43±0.91 8.116±0.027 8.163±0.066"),
        ({"calibration": "SlimPajama, 128 sequences"}, "64.25±0.33 63.86±0.90 8.788±0.041 8.793±0.049"),
        ({"calibration": "SlimPajama, 256 sequences"}, "64.28±0.61 64.46±0.64 8.681±0.039 8.691±0.042"),
        ({"calibration": "C4, 128 sequences"}, "64.70±0.57 64.51±0.71 8.972±0.057 8.997±0.092"),
        ({"calibration": "C4, 256 sequences"}, "64.52±0.56 64.51±0.62 8.870±0.045 8.938±0.161"),
    ],
    model="Llama-3.1-8B",
    method="GPTQ",
    format="INT3",
)

table(
    9, "Table 2",
    [
        {"protocol": "FP32","metric": "Mean accuracy","direction": "higher"},
        {"protocol": "FP32","metric": "σ ord","direction": "lower"},
        {"protocol": "Neumaier","metric": "Mean accuracy","direction": "higher"},
        {"protocol": "Neumaier","metric": "σ ord","direction": "lower"},
        {"protocol": "FP64","metric": "Mean accuracy","direction": "higher"},
        {"protocol": "FP64","metric": "σ ord","direction": "lower"},
    ],
    [
        ({"model": "Qwen3-0.6B","method": "GPTQ"}, "37.78 0.58 37.26 0.00 37.50 0.01"),
        ({"model": "Qwen3-0.6B","method": "GPTAQ"}, "40.99 0.34 41.22 0.00 40.30 0.48"),
        ({"model": "Qwen3-0.6B","method": "BoA"}, "37.26 0.27 37.13 0.00 37.61 0.00"),
        ({"model": "Qwen3-0.6B","method": "TurboBoA"}, "38.05 1.42 39.46 0.00 39.09 0.00"),
        ({"model": "Qwen3-8B","method": "GPTQ"}, "63.59 0.39 63.42 0.00 63.81 0.44"),
        ({"model": "Qwen3-8B","method": "GPTAQ"}, "63.27 0.51 63.54 0.00 63.23 0.58"),
        ({"model": "Qwen3-8B","method": "BoA"}, "54.14 0.58 53.87 0.02 53.49 0.48"),
        ({"model": "Qwen3-8B","method": "TurboBoA"}, "61.75 0.66 62.68 0.00 61.90 0.11"),
        ({"model": "Llama-3.2-1B","method": "GPTQ"}, "43.99 0.77 43.27 0.00 44.25 0.33"),
        ({"model": "Llama-3.2-1B","method": "GPTAQ"}, "48.85 0.75 48.95 0.00 48.42 0.80"),
        ({"model": "Llama-3.2-1B","method": "BoA"}, "50.69 0.29 50.85 0.00 50.49 0.07"),
        ({"model": "Llama-3.2-1B","method": "TurboBoA"}, "46.43 0.26 47.12 0.00 46.06 0.00"),
        ({"model": "Llama-3.1-8B","method": "GPTQ"}, "62.90 0.58 63.00 0.00 63.44 0.47"),
        ({"model": "Llama-3.1-8B","method": "GPTAQ"}, "65.12 0.48 65.51 0.00 64.99 0.44"),
        ({"model": "Llama-3.1-8B","method": "BoA"}, "66.29 0.32 66.75 0.13 66.55 0.28"),
        ({"model": "Llama-3.1-8B","method": "TurboBoA"}, "65.87 0.37 65.80 0.00 66.03 0.03"),
    ],
    benchmark="Eight-task mean",
    format="INT3",
    training="10 accumulation orders",
)

coverage("Extracted Table 1 (p. 5), Table 2 (p. 9). Table 1 retains reported deviations. Table 2 keeps the mean and order standard deviation in separate columns. Figure-only comparisons are omitted. Other tables, figures and appendix results remain outside this extraction.")
