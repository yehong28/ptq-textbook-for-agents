# Efficient Quantization of Mixture-of-Experts with Theoretical Generalization Guarantees
cols = [dict(benchmark="Model memory",metric="memory",unit="GB",direction="lower",shots=None)] + [
    dict(benchmark=x) for x in ["PIQA","ARC-e","ARC-c","BoolQ","HellaSwag","Winogrande","MathQA","MMLU","Avg"]]
table(9, "Table 1", cols, [
    (dict(method="Full-precision",effective_bits="16"), "96.8 83.68 83.50 59.64 85.05 83.99 76.4 41.61 67.85 72.72"),
    (dict(method="Uniform",effective_bits="3"), "19.3 82.32 80.05 57.42 86.09 81.51 75.14 39.43 64.84 70.85"),
    (dict(method="Uniform",effective_bits="2"), "13.1 76.44 67.68 43.60 72.51 72.93 65.27 28.58 42.79 58.73"),
    (dict(method="Router norm + Max var",effective_bits="2.75"), "17.7 81.83 80.47 56.31 85.57 81.05 74.98 38.29 61.55 70.01"),
    (dict(method="Router norm + Max var",effective_bits="2.625"), "16.9 81.45 78.62 54.86 85.60 80.57 74.66 36.75 59.78 69.04"),
    (dict(method="Router norm + Max var",effective_bits="2.5"), "16.1 80.79 78.41 54.44 85.14 79.36 74.35 36.28 58.23 68.38"),
    (dict(method="Router norm + Max var",effective_bits="2.375"), "15.3 80.20 75.38 51.19 84.92 78.69 73.80 33.47 56.07 66.72"),
    (dict(method="Router norm + Max var",effective_bits="2.25"), "14.5 80.41 72.90 50.09 84.04 77.46 73.95 31.96 55.53 65.79"),
    (dict(method="Router norm + Max var",effective_bits="2.125"), "13.8 78.94 74.45 51.02 80.12 76.56 70.17 31.29 51.56 64.26"),
    (dict(method="Router norm + Max var",effective_bits="2.0"), "13.1 77.26 71.17 46.84 80.61 74.17 69.93 30.18 50.34 62.56"),
    (dict(method="Router norm + Max var",effective_bits="1.75"), "11.7 75.03 69.53 42.92 73.64 70.03 68.35 27.04 44.82 58.95"),
    (dict(method="PMQ",effective_bits="2.75"), "17.7 82.05 78.87 56.48 84.80 81.15 75.30 38.39 61.79 69.85"),
    (dict(method="PMQ",effective_bits="2.625"), "16.9 81.56 78.41 52.99 83.67 80.04 74.66 38.26 59.76 68.67"),
    (dict(method="PMQ",effective_bits="2.5"), "16.1 80.63 76.94 53.33 83.15 80.02 74.98 37.15 54.05 67.53"),
    (dict(method="PMQ",effective_bits="2.375"), "15.3 80.47 73.32 50.00 81.93 78.54 74.66 35.18 53.34 65.93"),
    (dict(method="PMQ",effective_bits="2.25"), "14.5 80.14 72.14 49.32 83.15 77.62 74.19 33.70 51.00 65.16"),
    (dict(method="PMQ",effective_bits="2.125"), "13.8 79.00 75.51 49.91 72.26 76.76 72.30 34.07 50.53 63.79"),
    (dict(method="PMQ",effective_bits="2.0"), "13.1 76.93 71.93 46.59 78.65 74.88 73.24 31.83 48.60 62.83"),
    (dict(method="PMQ",effective_bits="1.75"), "11.7 76.66 69.19 44.28 79.63 70.85 71.19 29.88 42.52 60.53"),
    (dict(method="Hessian",effective_bits="2.5"), "17.0 80.21 76.38 51.20 81.11 78.05 72.97 35.27 56.21 67.18"),
    (dict(method="Hessian",effective_bits="2.25"), "15.3 79.21 72.41 46.70 79.15 76.38 71.25 31.97 50.60 63.47"),
    (dict(method="Hessian",effective_bits="2.0"), "13.6 75.32 67.26 45.01 70.29 71.90 69.11 31.07 40.85 58.85"),
    (dict(method="BSP",effective_bits="2.5"), "17.0 68.23 54.97 28.38 68.16 55.61 62.19 24.07 27.74 49.07"),
    (dict(method="Slim-LLM",effective_bits="2.0"), "13.6 61.70 49.07 28.24 66.18 44.10 57.54 23.62 25.43 44.49"),
], model="Mixtral 8x7B", metric="accuracy", direction="higher", shots="0", unit="%", notes="Bits are averages per expert.")
table(9, "Table 1", cols, [
    (dict(method="Full-precision",effective_bits="16"), "281.2 85.12 84.01 60.12 86.23 84.50 77.40 42.10 68.20 76.31"),
    (dict(method="Uniform",effective_bits="3"), "57.5 81.45 76.68 53.07 78.53 74.23 68.19 36.21 55.46 65.48"),
    (dict(method="Uniform",effective_bits="2"), "38.6 55.98 31.31 22.78 57.92 29.23 50.12 21.64 23.24 36.53"),
    (dict(method="Router norm + Max var",effective_bits="2.5"), "46.7 80.14 71.25 47.27 73.49 65.11 64.40 30.62 48.16 60.10"),
    (dict(method="Router norm + Max var",effective_bits="2.25"), "43.0 79.27 69.61 46.25 72.23 64.75 65.43 29.45 46.33 59.17"),
    (dict(method="Router norm + Max var",effective_bits="2.0"), "38.6 78.56 64.18 41.30 68.26 61.91 61.25 27.14 40.09 55.34"),
    (dict(method="Router norm + Max var",effective_bits="1.75"), "35.2 75.14 63.22 37.12 65.96 52.95 59.59 25.19 32.36 51.44"),
    (dict(method="PMQ",effective_bits="2.5"), "46.7 79.49 70.62 46.84 74.28 68.64 65.35 29.88 50.40 60.69"),
    (dict(method="PMQ",effective_bits="2.25"), "43.0 78.78 69.15 42.41 55.14 62.29 61.96 28.91 44.16 55.35"),
    (dict(method="PMQ",effective_bits="2.0"), "38.6 76.55 66.16 39.85 69.48 60.11 59.83 27.00 39.43 54.80"),
    (dict(method="PMQ",effective_bits="1.75"), "35.2 72.20 56.90 32.59 59.33 49.43 57.38 24.82 30.30 47.87"),
], model="Mixtral 8x22B", metric="accuracy", direction="higher", shots="0", unit="%", notes="Bits are averages per expert.")
table(10, "Table 2", [dict(effective_bits=x) for x in "2.75 2.625 2.5 2.375 2.25 2.125".split()], [
    (dict(method="MaxVar"), "69.51 68.51 66.01 64.24 63.88 60.65"),
    (dict(method="Router norm"), "69.92 68.35 67.01 64.97 63.84 61.54"),
    (dict(method="Router norm + MaxVar"), "69.50 68.40 67.17 65.31 64.26 61.43"),
], model="Mixtral 8x7B", benchmark="8 tasks", shots="0", metric="average accuracy", direction="higher", unit="%", mixed_precision="Bit choices 2, 3")
table(10, "Table 2", [dict(effective_bits=x) for x in "2.75 2.5 2.25 2.0 1.75".split()], [
    (dict(method="MaxVar"), "69.37 67.90 63.97 60.44 58.11"),
    (dict(method="Router norm"), "54.23 49.78 48.12 44.96 42.92"),
    (dict(method="Router norm + MaxVar"), "70.01 68.38 65.79 62.56 58.95"),
], model="Mixtral 8x7B", benchmark="8 tasks", shots="0", metric="average accuracy", direction="higher", unit="%", mixed_precision="Bit choices 1, 2, 3")
coverage("Tables 1 and 2, Mixtral task scores, memory and ranking ablation. Router correlations, Switch Transformer and figures excluded.")
