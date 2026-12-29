# ICLR | bITW1JwxpG

table(
    8, "Table 1",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "ArcC","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "ArcE","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "BoolQ","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "HSwag","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "PiQA","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher","shots": "0","unit": "%"},
    ],
    [
        ({"model": "Llama-3.1-8B","method": "BF16","protocol": "Rotation –, PPL context 4096"}, "5.84 8.43 51.28 81.61 82.05 60.06 80.14 71.03"),
        ({"model": "Llama-3.1-8B","method": "QTIP-3INST","protocol": "Rotation Hadamard, PPL context 4096"}, "8.48 11.93 39.85 73.15 78.47 51.99 75.63 63.82"),
        ({"model": "Llama-3.1-8B","method": "XOR-Trellis","protocol": "Rotation Hadamard, PPL context 4096"}, "8.10 11.45 39.80 73.15 75.26 53.61 76.88 63.74"),
        ({"model": "Llama-3.1-8B","method": "XOR-Trellis","protocol": "Rotation None, PPL context 4096"}, "8.69 12.23 37.97 68.69 76.06 51.13 75.24 61.82"),
        ({"model": "Llama-3.1-8B","method": "XOR-Trellis + D-weighted","protocol": "Rotation None, PPL context 4096"}, "8.06 11.40 38.48 72.39 79.63 53.30 76.82 64.12"),
        ({"model": "Llama-3.1-8B","method": "XOR-Trellis + D-weighted + energy ordering","protocol": "Rotation None, PPL context 4096"}, "8.00 11.34 42.24 75.04 78.26 53.22 75.73 64.90"),
        ({"model": "Llama-3.1-8B-Instruct","method": "BF16","protocol": "Rotation –, PPL context 2048"}, "7.22 10.44 51.71 81.82 84.10 59.05 79.92 71.32"),
        ({"model": "Llama-3.1-8B-Instruct","method": "QTIP-3INST","protocol": "Rotation Hadamard, PPL context 2048"}, "10.57 14.92 43.43 76.60 82.17 51.51 77.15 66.17"),
        ({"model": "Llama-3.1-8B-Instruct","method": "XOR-Trellis","protocol": "Rotation Hadamard, PPL context 2048"}, "10.06 14.31 43.00 76.94 82.45 52.07 75.90 66.07"),
        ({"model": "Llama-3.1-8B-Instruct","method": "XOR-Trellis","protocol": "Rotation None, PPL context 2048"}, "10.53 14.74 37.20 70.75 80.83 51.89 74.10 62.95"),
        ({"model": "Llama-3.1-8B-Instruct","method": "XOR-Trellis + D-weighted","protocol": "Rotation None, PPL context 2048"}, "9.64 13.66 43.43 76.81 79.24 53.26 77.20 65.99"),
        ({"model": "Llama-3.1-8B-Instruct","method": "XOR-Trellis + D-weighted + energy ordering","protocol": "Rotation None, PPL context 2048"}, "9.73 13.70 44.45 77.02 82.78 53.23 76.33 66.76"),
        ({"model": "Llama-3.1-70B-Instruct","method": "BF16","protocol": "Rotation –, PPL context 8192"}, "3.52 6.46 63.31 83.75 87.68 84.63 83.79 80.63"),
        ({"model": "Llama-3.1-70B-Instruct","method": "QTIP-3INST","protocol": "Rotation Hadamard, PPL context 8192"}, "6.31 8.02 58.19 82.41 87.46 80.15 81.61 77.96"),
        ({"model": "Llama-3.1-70B-Instruct","method": "XOR-Trellis","protocol": "Rotation Hadamard, PPL context 8192"}, "5.80 7.69 59.47 81.44 86.91 81.48 81.39 78.14"),
        ({"model": "Llama-3.1-70B-Instruct","method": "XOR-Trellis","protocol": "Rotation None, PPL context 8192"}, "6.11 7.90 58.45 80.77 85.50 80.83 81.28 77.37"),
        ({"model": "Llama-3.1-70B-Instruct","method": "XOR-Trellis + D-weighted","protocol": "Rotation None, PPL context 8192"}, "5.62 7.58 60.84 81.94 85.93 81.18 82.26 78.43"),
        ({"model": "Llama-3.1-70B-Instruct","method": "XOR-Trellis + D-weighted + energy ordering","protocol": "Rotation None, PPL context 8192"}, "5.52 7.41 58.70 81.73 86.67 81.55 81.07 77.94"),
    ],

)

coverage("Extracted Table 1 (p. 8). Rotated and unrotated XOR-Trellis rows are separate. Weight-only Hessian and LLVQ panels remain untranscribed. Other tables, figures and appendix results remain outside this extraction.")
