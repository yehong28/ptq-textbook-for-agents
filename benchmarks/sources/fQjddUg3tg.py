# ICLR | fQjddUg3tg

table(
    8, "Table 2",
    [
        {"benchmark": "LongBench Single QA"},
        {"benchmark": "LongBench Multi QA"},
        {"benchmark": "LongBench Summ."},
        {"benchmark": "LongBench Few-shot"},
        {"benchmark": "LongBench Synth."},
        {"benchmark": "LongBench Code"},
        {"benchmark": "RULER NIAH"},
        {"benchmark": "RULER Trace"},
        {"benchmark": "RULER Words"},
        {"benchmark": "RULER QA"},
    ],
    [
        ({"model": "Llama 3.1-8B","method": "Dense","protocol": "FlexPrefill γ=.85"}, "43.00 46.55 28.88 69.18 54.80 61.81 99.51 98.75 71.77 72.27"),
        ({"model": "Llama 3.1-8B","method": "Sparse","protocol": "FlexPrefill γ=.85"}, "41.64 40.48 28.50 67.70 43.50 64.53 96.83 96.09 62.36 70.31"),
        ({"model": "Llama 3.1-8B","method": "Mixed","protocol": "FlexPrefill γ=.85"}, "42.94 44.01 28.67 67.58 48.00 61.91 98.83 98.13 71.91 70.70"),
        ({"model": "Llama 3.1-8B","method": "Sparse","protocol": "XAttention τ=.5"}, "34.20 35.61 28.56 66.13 37.25 63.62 83.13 55.78 70.22 57.03"),
        ({"model": "Llama 3.1-8B","method": "Mixed","protocol": "XAttention τ=.5"}, "38.88 40.80 28.57 68.01 42.55 63.49 86.87 93.59 74.90 60.16"),
        ({"model": "Llama 3.1-8B","method": "Sparse","protocol": "SeerAttention density=0.16"}, "42.23 41.82 26.98 67.80 50.98 48.13 94.80 94.38 68.21 66.89"),
        ({"model": "Llama 3.1-8B","method": "Mixed","protocol": "SeerAttention density=0.16"}, "42.29 42.80 27.49 67.22 54.22 54.81 97.53 97.03 67.71 67.58"),
        ({"model": "Llama 3.3-70B","method": "Dense","protocol": "FlexPrefill γ=.85"}, "46.35 57.69 28.34 71.17 55.41 52.77 99.75 100.00 95.68 77.08"),
        ({"model": "Llama 3.3-70B","method": "Sparse","protocol": "FlexPrefill γ=.85"}, "43.08 52.98 28.36 71.65 40.07 45.93 99.44 99.67 79.28 69.17"),
        ({"model": "Llama 3.3-70B","method": "Mixed","protocol": "FlexPrefill γ=.85"}, "46.53 55.15 28.59 71.97 49.65 49.02 99.90 100.00 89.07 70.83"),
        ({"model": "Llama 3.3-70B","method": "Sparse","protocol": "XAttention τ=.5"}, "36.36 45.41 28.89 72.94 35.83 42.65 74.80 31.25 54.17 60.42"),
        ({"model": "Llama 3.3-70B","method": "Mixed","protocol": "XAttention τ=.5"}, "43.00 51.74 28.34 74.48 52.86 48.08 79.88 99.38 76.67 57.29"),
        ({"model": "Phi-4 14B","method": "Dense","protocol": "FlexPrefill γ=.85"}, "36.46 28.26 27.07 69.94 35.33 68.51 94.24 100.00 94.53 76.95"),
        ({"model": "Phi-4 14B","method": "Sparse","protocol": "FlexPrefill γ=.85"}, "34.47 26.35 26.97 69.44 27.58 68.10 88.79 99.53 90.66 78.91"),
        ({"model": "Phi-4 14B","method": "Mixed","protocol": "FlexPrefill γ=.85"}, "36.34 27.37 27.03 70.74 32.38 68.31 93.90 100.00 93.78 78.13"),
        ({"model": "Phi-4 14B","method": "Sparse","protocol": "XAttention τ=.5"}, "30.15 23.97 26.70 65.20 17.24 65.17 79.89 64.71 91.98 69.85"),
        ({"model": "Phi-4 14B","method": "Mixed","protocol": "XAttention τ=.5"}, "33.09 24.77 27.23 67.56 34.53 68.45 84.32 99.71 93.91 72.79"),
    ],
    metric="Score",
    direction="higher",
)

coverage("Extracted Table 2 (p. 8). The selector and attention method are recorded separately. Video quality and kernel timing are omitted. Other tables, figures and appendix results remain outside this extraction.")
