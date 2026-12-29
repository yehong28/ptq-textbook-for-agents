# Q396 | MiniCache: KV Cache Compression in Depth Dimension for Large Language Models

table(
    9, "Table 1",
    [
        {"split": "LCC"},
        {"split": "RepoBench-P"},
        {"split": "PR-en"},
        {"split": "TREC"},
        {"split": "2wikimqa"},
        {"split": "GovReport"},
        {"split": "MQA-zh"},
        {"split": "Average"},
    ],
    [
        ({"method": "Baseline","model": "Llama-2-7B-Chat","protocol": "Compression ratio 1x"}, "58.16 52.19 10.12 64.00 31.12 27.09 10.12 36.41"),
        ({"method": "RTN [76]","model": "Llama-2-7B-Chat","protocol": "Compression ratio 3.21x"}, "15.44 8.76 0.79 4.00 0.30 1.93 0.07 4.90"),
        ({"method": "SmoothQuant [73]","model": "Llama-2-7B-Chat","protocol": "Compression ratio 2.15x"}, "35.31 32.18 0.79 28.75 7.45 11.83 1.68 16.28"),
        ({"method": "KIVI-2 [11]","model": "Llama-2-7B-Chat","protocol": "Compression ratio 3.95x"}, "49.32 43.71 4.50 63.00 24.07 24.73 10.24 31.51"),
        ({"method": "MiniCache","model": "Llama-2-7B-Chat","protocol": "Compression ratio 5.02x"}, "58.03 52.01 9.00 64.00 30.58 25.32 10.13 35.44"),
        ({"method": "Baseline","model": "Llama-2-13B-Chat","protocol": "Compression ratio 1x"}, "48.06 50.08 14.25 68.50 13.09 27.76 7.23 32.71"),
        ({"method": "RTN [76]","model": "Llama-2-13B-Chat","protocol": "Compression ratio 3.21x"}, "20.89 18.62 0.33 0.00 0.52 1.68 0.16 6.03"),
        ({"method": "SmoothQuant [73]","model": "Llama-2-13B-Chat","protocol": "Compression ratio 2.15x"}, "32.17 33.86 2.65 48.00 3.53 12.47 0.47 19.16"),
        ({"method": "KIVI-2 [11]","model": "Llama-2-13B-Chat","protocol": "Compression ratio 3.95x"}, "48.60 48.81 13.50 68.00 14.32 25.70 7.01 32.42"),
        ({"method": "MiniCache","model": "Llama-2-13B-Chat","protocol": "Compression ratio 5.02x"}, "48.75 48.59 13.00 68.00 14.36 26.57 7.99 32.61"),
        ({"method": "Baseline","model": "Mistral-7B","protocol": "Compression ratio 1x"}, "68.06 60.46 17.71 68.00 10.87 20.09 17.10 37.33"),
        ({"method": "RTN [76]","model": "Mistral-7B","protocol": "Compression ratio 3.21x"}, "27.98 26.18 3.34 13.00 1.11 2.49 0.45 10.51"),
        ({"method": "SmoothQuant [73]","model": "Mistral-7B","protocol": "Compression ratio 2.15x"}, "40.63 35.14 3.40 30.50 6.03 5.00 4.12 17.55"),
        ({"method": "KIVI-2 [11]","model": "Mistral-7B","protocol": "Compression ratio 3.95x"}, "65.16 58.33 12.43 65.00 11.03 13.22 13.87 33.43"),
        ({"method": "MiniCache","model": "Mistral-7B","protocol": "Compression ratio 5.02x"}, "68.89 60.98 13.92 67.00 10.50 18.06 7.88 35.75"),
        ({"method": "Baseline","model": "Mistral-7B-Instruct","protocol": "Compression ratio 1x"}, "55.51 48.96 60.00 71.00 27.33 32.85 42.74 48.32"),
        ({"method": "RTN [76]","model": "Mistral-7B-Instruct","protocol": "Compression ratio 3.21x"}, "32.36 33.23 0.67 1.00 2.25 10.03 2.30 11.55"),
        ({"method": "SmoothQuant [73]","model": "Mistral-7B-Instruct","protocol": "Compression ratio 2.15x"}, "43.84 38.63 4.79 39.50 10.34 23.61 8.33 24.43"),
        ({"method": "KIVI-2 [11]","model": "Mistral-7B-Instruct","protocol": "Compression ratio 3.95x"}, "53.13 48.60 47.50 69.00 20.68 29.37 33.88 43.74"),
        ({"method": "MiniCache","model": "Mistral-7B-Instruct","protocol": "Compression ratio 5.02x"}, "54.79 51.02 64.14 71.00 24.97 31.46 27.54 46.99"),
    ],
    metric="Score",
    benchmark="LongBench",
    direction="higher",
)

table(
    9, "Table 2",
    [
        {"benchmark": "COQA"},
        {"benchmark": "GSM8K"},
        {"benchmark": "TruthfulQA"},
    ],
    [
        ({"method": "MiniCache","protocol": "Retention threshold γ = 0"}, "0.603 0.108 29.813"),
        ({"method": "MiniCache","protocol": "Retention threshold γ = 0.01"}, "0.620 0.126 30.226"),
        ({"method": "MiniCache","protocol": "Retention threshold γ = 0.02"}, "0.630 0.143 33.903"),
        ({"method": "MiniCache","protocol": "Retention threshold γ = 0.05"}, "0.647 0.152 33.213"),
        ({"method": "MiniCache","protocol": "Retention threshold γ = 0.1"}, "0.643 0.152 33.903"),
        ({"method": "MiniCache","protocol": "Retention threshold γ = 1"}, "0.643 0.159 33.743"),
    ],
    metric="Score",
    model="LLaMA-2-7B",
    direction="higher",
)

coverage("Extracted Table 1 (p. 9), Table 2 (p. 9). Both main-body tables. The latency, memory and interpolation plots are separate. Other tables, figures and appendix results remain outside this extraction.")
