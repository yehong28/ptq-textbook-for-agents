# OSTQuant: Refining Large Language Model Quantization with Orthogonal and Scaling Transformations for Better Distribution Fitting
models = ["LLaMA-3 8B", "LLaMA-3 70B", "LLaMA-2 7B", "LLaMA-2 13B", "LLaMA-2 70B", "LLaMA 7B", "LLaMA 13B", "LLaMA 30B"]
ppl = dict(benchmark="WikiText2", metric="perplexity", direction="lower")
acc = dict(benchmark="BoolQ, HellaSwag, LAMBADA, OpenBookQA, PIQA, SIQA, WinoGrande, ARC-Easy, ARC-Challenge", metric="average accuracy", direction="higher", shots="0")
w4 = dict(weight_bits="4", activation_bits="4", kv_bits="4")
table(8, "Table 1", [ppl, dict(benchmark="ARC-Easy", metric="accuracy", direction="higher"), dict(benchmark="ARC-Challenge", metric="accuracy", direction="higher")], [
    (dict(model=models[2], training="Origin loss"), "5.38 69.87 42.41"),
    (dict(model=models[2], training="KL-Top loss"), "5.94 72.69 44.62"),
    (dict(model=models[3], training="Origin loss"), "5.12 75.09 46.08"),
    (dict(model=models[3], training="KL-Top loss"), "5.25 75.29 47.10"),
    (dict(model=models[0], training="Origin loss"), "6.80 76.68 49.26"),
    (dict(model=models[0], training="KL-Top loss"), "7.29 76.73 49.32"),
], method="OSTQuant")
table(9, "Table 2", [dict(c, model=m) for m in models for c in (acc,ppl)], [
    (dict(method="FloatingPoint", weight_bits="16", activation_bits="16", kv_bits="16"), "68.09 6.14 73.81 2.86 65.21 5.47 67.61 4.88 71.59 3.32 64.48 5.68 66.67 5.09 70.00 4.10"),
    (dict(method="RTN", weight_bits="4", activation_bits="16", kv_bits="16"), "63.70 8.13 31.15 1e5 61.27 7.02 60.24 6.39 69.62 3.87 62.67 7.94 63.45 8.60 65.69 6.13"),
    (dict(method="SmoothQuant", weight_bits="4", activation_bits="16", kv_bits="16"), "62.79 8.12 67.94 6.70 58.88 8.03 62.03 5.86 65.93 5.50 62.24 7.46 62.69 18.75 65.69 5.80"),
    (dict(method="GPTQ", weight_bits="4", activation_bits="16", kv_bits="16"), "61.03 7.43 31.45 9e3 60.86 9.84 64.71 5.79 70.96 3.94 60.15 7.93 64.36 6.58 66.95 5.26"),
    (dict(method="Omniquant", weight_bits="4", activation_bits="16", kv_bits="16"), "65.66 7.19 - - 63.19 5.74 66.38 5.02 71.04 3.47 63.42 5.86 66.22 5.21 69.07 4.25"),
    (dict(method="AWQ", weight_bits="4", activation_bits="16", kv_bits="16"), "67.03 7.36 68.92 5.92 63.89 5.83 66.25 5.07 70.88 4.03 63.30 5.97 65.58 5.28 69.44 4.28"),
    (dict(method="QuaRot", weight_bits="4", activation_bits="16", kv_bits="16"), "67.27 6.53 72.93 3.53 64.30 5.62 66.95 5.00 71.21 3.41 63.40 5.83 65.91 5.20 69.73 4.27"),
    (dict(method="SpinQuant", weight_bits="4", activation_bits="16", kv_bits="16"), "66.54 6.49 72.90 3.49 63.59 5.58 67.14 5.00 71.12 3.43 63.94 5.76 66.32 5.16 69.62 4.21"),
    (dict(method="OSTQuant", weight_bits="4", activation_bits="16", kv_bits="16"), "67.80 6.53 73.69 3.19 64.37 5.64 67.31 4.94 71.48 3.41 64.13 5.81 66.62 5.21 69.84 4.19"),
    (dict(method="RTN", weight_bits="4", activation_bits="4", kv_bits="16"), "33.42 6e2 31.21 8e3 32.44 nan 30.86 8e3 30.90 7e4 32.51 7e3 31.63 3e4 31.57 2e3"),
    (dict(method="SmoothQuant", weight_bits="4", activation_bits="4", kv_bits="16"), "33.04 1e3 34.67 2e2 32.13 nan 34.26 1e3 35.86 3e2 34.42 3e2 33.29 6e2 34.64 1e3"),
    (dict(method="GPTQ", weight_bits="4", activation_bits="4", kv_bits="16"), "32.98 5e2 31.47 4e4 32.72 nan 30.11 4e3 30.86 nan 32.12 1e3 31.51 3e3 30.88 2e3"),
    (dict(method="QuaRot", weight_bits="4", activation_bits="4", kv_bits="16"), "61.69 8.02 65.56 6.35 61.87 6.05 65.13 5.35 69.96 3.78 61.76 6.22 64.46 5.50 68.14 4.57"),
    (dict(method="SpinQuant", weight_bits="4", activation_bits="4", kv_bits="16"), "64.11 7.28 66.99 6.10 57.37 6.78 63.23 5.24 70.58 3.68 61.82 6.08 64.59 5.36 68.08 4.53"),
    (dict(method="OSTQuant", weight_bits="4", activation_bits="4", kv_bits="16"), "65.14 7.24 72.21 3.97 63.90 5.60 66.24 5.14 70.92 3.57 62.72 6.04 65.80 5.40 68.52 4.43"),
    (dict(method="RTN", weight_bits="4", activation_bits="4", kv_bits="4"), "33.18 7e2 30.82 8e3 32.67 nan 30.93 7e3 31.73 7e4 32.87 1e4 31.33 3e4 31.64 2e3"),
    (dict(method="SmoothQuant", weight_bits="4", activation_bits="4", kv_bits="4"), "32.96 1e3 33.76 3e2 32.12 nan 33.36 1e3 35.54 3e2 33.32 3e2 33.28 5e2 34.65 1e3"),
    (dict(method="GPTQ", weight_bits="4", activation_bits="4", kv_bits="4"), "33.71 6e2 31.20 4e4 33.52 nan 27.85 5e3 31.09 nan 31.80 2e3 30.63 3e3 31.07 2e3"),
    (dict(method="Omniquant", weight_bits="4", activation_bits="4", kv_bits="4"), "32.33 4e2 - - 48.40 14.26 50.35 12.30 - - 48.46 11.26 45.63 10.87 45.04 12.35"),
    (dict(method="QuaRot", weight_bits="4", activation_bits="4", kv_bits="4"), "61.38 8.18 65.33 6.6 61.48 6.11 65.16 5.39 70.30 3.80 61.22 6.26 64.59 5.53 68.08 4.60"),
    (dict(method="SpinQuant", weight_bits="4", activation_bits="4", kv_bits="4"), "64.10 7.35 66.31 6.24 62.01 5.96 64.13 5.74 70.57 3.61 61.32 6.12 64.95 5.39 68.14 4.55"),
    (dict(method="OSTQuant", weight_bits="4", activation_bits="4", kv_bits="4"), "65.37 7.29 71.69 4.01 63.18 5.91 65.41 5.25 70.84 3.59 62.55 6.07 65.43 5.40 68.20 4.42"),
])
table(9, "Table 3", [dict(metric=m, protocol="Batch 4, sequence " + l) for m in ("prefill speedup", "memory saving factor") for l in ("256","512","1024","2048","4096","8192")], [
    (dict(model="LLaMA 7B"), "2.24 2.27 2.23 2.14 2.11 2.02 3.48 3.34 3.12 2.86 2.57 2.34"),
    (dict(model="LLaMA 8B"), "2.42 2.52 2.52 2.43 2.36 2.23 3.48 3.36 3.12 2.77 2.38 2.00"),
    (dict(model="LLaMA 13B"), "2.62 2.68 2.63 2.52 2.83 2.32 3.64 3.51 3.30 3.02 2.70 2.43"),
    (dict(model="LLaMA 30B"), "3.18 3.01 2.98 3.40 2.84 2.68 3.70 3.59 3.42 3.15 2.83 2.53"),
], benchmark="Transformer block vs FP16", hardware="3090 GPU", direction="higher", unit="×", method="OSTQuant", format="4-bit")
table(10, "Table 4", [ppl,acc], [
    (dict(protocol="Baseline"), "nan 33.51"),
    (dict(protocol="+R res"), "9.70 54.33"),
    (dict(protocol="+S res"), "9.46 53.74"),
    (dict(protocol="+R dn"), "6.16 61.75"),
    (dict(protocol="+S u|d"), "6.00 61.79"),
    (dict(protocol="+R qk"), "5.92 62.35"),
    (dict(protocol="+S qk"), "5.92 62.56"),
    (dict(protocol="+R ov"), "5.94 63.11"),
    (dict(protocol="+S ov"), "5.91 63.18"),
], method="OSTQuant", model=models[2], **w4)
table(10, "Table 5", [acc], [
    (dict(model=models[2], training="Cayley SGD, 150 steps, LR1 1.50, LR2 0.20"), "63.11"),
    (dict(model=models[2], training="Riemann SGD, 500 steps, LR1 0.10, LR2 0.02"), "63.09"),
    (dict(model=models[2], training="Riemann Adam, 150 steps, LR1 0.02, LR2 1e-3"), "63.18"),
    (dict(model=models[3], training="Cayley SGD, 200 steps, LR1 1.50, LR2 0.2"), "64.77"),
    (dict(model=models[3], training="Riemann SGD, 500 steps, LR1 0.1, LR2 0.02"), "65.19"),
    (dict(model=models[3], training="Riemann Adam, 150 steps, LR1 0.02, LR2 0.002"), "65.41"),
], method="OSTQuant", **w4)
table(10, "Table 6", [dict(c, weight_bits="3", format="W3 only") for c in (acc,ppl)] + [dict(c, **w4) for c in (acc,ppl)], [
    (dict(protocol="k=5"), "61.87 6.06 62.4 5.99"),
    (dict(protocol="k=50"), "61.88 6.116 62.13 5.96"),
    (dict(protocol="k=100"), "61.75 6.13 62.38 5.95"),
    (dict(protocol="k=500"), "62.18 6.07 62.34 5.96"),
    (dict(protocol="k=1000"), "62.30 6.06 63.18 5.96"),
    (dict(protocol="k=5000"), "61.25 6.06 62.44 5.93"),
    (dict(protocol="k=10000"), "61.21 6.12 62.11 5.94"),
], model=models[2], method="OSTQuant")
coverage("Main Tables 1–6, including printed nonfinite and unavailable cells. Plots and appendix excluded.")
