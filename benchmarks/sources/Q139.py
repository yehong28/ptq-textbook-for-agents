# FlatQuant: Flatness Matters for LLM Quantization
def method(name, quantizer, model=None):
    b = "16" if name == "FP16" else "4"
    config = dict(method=name, weight_bits=b, activation_bits=b)
    if quantizer != "-":
        config.update(protocol="Weight quantizer " + quantizer)
    if model:
        config.update(model="LLaMA-" + model)
    if name == "FLATQUANT":
        config.update(calibration="WikiText-2, 128 sentences of 2048 tokens, 15 epochs")
    return config


models = ["LLaMA-" + n for n in ("2-7B", "2-13B", "2-70B", "3-8B", "3-70B")]
ppl = [dict(benchmark=b, metric="perplexity", direction="lower") for b in ("WikiText-2", "C4")]
table(6, "Table 1", [dict(model=m, **c) for c in ppl for m in models], [
    (method("FP16", "-"), "5.47 4.88 3.32 6.14 2.86 7.26 6.73 5.71 9.45 7.17"),
    (method("SmoothQuant", "RTN"), "83.12 35.88 26.01 210.19 9.60 77.27 43.19 34.61 187.93 16.90"),
    (method("OmniQuant", "RTN"), "14.74 12.28 - - - 21.40 16.24 - - -"),
    (method("AffineQuant", "RTN"), "12.69 11.45 - - - 15.76 13.97 - - -"),
    (method("QuaRot", "RTN"), "8.56 6.10 4.14 10.60 55.44 11.86 8.67 6.42 17.19 79.48"),
    (method("SpinQuant", "RTN"), "6.14 5.44 3.82 7.96 7.58 9.19 8.11 6.26 13.45 15.39"),
    (method("FLATQUANT", "RTN"), "5.79 5.12 3.55 6.98 3.78 7.79 7.09 5.91 11.13 7.86"),
    (method("QUIK-4B", "GPTQ"), "8.87 7.78 6.91 - - - - - - -"),
    (method("QuaRot", "GPTQ"), "6.10 5.40 3.79 8.16 6.60 8.32 7.54 6.12 13.38 12.87"),
    (method("SpinQuant", "GPTQ"), "5.96 5.24 3.70 7.39 6.21 8.28 7.48 6.07 12.19 12.82"),
    (method("FLATQUANT", "GPTQ"), "5.78 5.11 3.54 6.90 3.77 7.86 7.11 5.92 11.21 7.93"),
])
qa = "ARC-C ARC-E HellaSwag LAMBADA PIQA Winogrande Avg".split()
table(7, "Table 2", [dict(benchmark=b) for b in qa], [
    (method("FP16", "-", "2-7B"), "46.16 74.54 75.98 73.92 79.05 69.06 69.79"),
    (method("QuaRot", "RTN", "2-7B"), "36.60 61.41 65.07 48.06 72.20 63.06 57.73"),
    (method("SpinQuant", "RTN", "2-7B"), "39.42 65.32 71.45 66.16 75.30 63.46 63.52"),
    (method("FLATQUANT", "RTN", "2-7B"), "43.26 72.05 73.64 72.04 77.26 69.53 67.96"),
    (method("QuaRot", "GPTQ", "2-7B"), "42.32 68.35 72.53 65.40 76.33 65.11 65.01"),
    (method("SpinQuant", "GPTQ", "2-7B"), "41.72 69.28 72.90 71.28 76.17 66.06 66.23"),
    (method("FLATQUANT", "GPTQ", "2-7B"), "43.00 71.21 73.31 72.06 77.53 67.72 67.47"),
    (method("FP16", "-", "2-13B"), "49.15 77.44 79.39 76.73 80.47 72.14 72.55"),
    (method("QuaRot", "RTN", "2-13B"), "42.83 69.95 73.54 65.62 77.69 67.88 66.25"),
    (method("SpinQuant", "RTN", "2-13B"), "43.69 72.43 75.52 72.42 78.40 68.90 68.56"),
    (method("FLATQUANT", "RTN", "2-13B"), "48.04 76.64 77.59 76.60 79.38 70.24 71.42"),
    (method("QuaRot", "GPTQ", "2-13B"), "45.48 73.27 76.03 69.01 79.05 70.64 68.91"),
    (method("SpinQuant", "GPTQ", "2-13B"), "49.15 77.19 76.86 73.86 78.67 69.85 70.93"),
    (method("FLATQUANT", "GPTQ", "2-13B"), "48.38 76.94 77.88 76.40 79.65 70.56 71.64"),
    (method("FP16", "-", "2-70B"), "57.17 81.02 83.81 79.60 82.70 77.98 77.05"),
    (method("QuaRot", "RTN", "2-70B"), "52.22 76.60 79.96 74.61 81.12 76.32 73.47"),
    (method("SpinQuant", "RTN", "2-70B"), "55.03 79.17 81.76 78.87 81.45 74.27 75.09"),
    (method("FLATQUANT", "RTN", "2-70B"), "56.14 80.30 83.01 79.60 82.75 77.90 76.62"),
    (method("QuaRot", "GPTQ", "2-70B"), "55.46 79.76 81.58 79.35 81.83 76.09 75.68"),
    (method("SpinQuant", "GPTQ", "2-70B"), "55.38 79.04 82.57 78.75 82.37 78.22 76.06"),
    (method("FLATQUANT", "GPTQ", "2-70B"), "56.40 80.09 82.91 80.01 82.92 76.87 76.53"),
    (method("FP16", "-", "3-8B"), "53.50 77.57 79.12 75.51 80.74 72.93 73.23"),
    (method("QuaRot", "RTN", "3-8B"), "38.65 66.54 68.82 57.20 71.82 65.04 61.34"),
    (method("SpinQuant", "RTN", "3-8B"), "45.73 71.38 74.07 67.67 76.66 66.38 66.98"),
    (method("FLATQUANT", "RTN", "3-8B"), "50.00 75.80 76.80 72.91 79.16 72.69 71.23"),
    (method("QuaRot", "GPTQ", "3-8B"), "45.73 70.83 72.97 62.70 75.35 67.17 65.79"),
    (method("SpinQuant", "GPTQ", "3-8B"), "47.27 74.20 74.55 70.29 77.37 68.51 68.70"),
    (method("FLATQUANT", "GPTQ", "3-8B"), "50.51 75.88 76.49 73.20 79.00 72.93 71.33"),
    (method("FP16", "-", "3-70B"), "64.25 85.94 84.93 79.37 84.44 80.74 79.95"),
    (method("QuaRot", "RTN", "3-70B"), "22.18 34.30 32.15 13.35 57.67 52.49 35.36"),
    (method("SpinQuant", "RTN", "3-70B"), "44.03 69.07 74.57 63.34 76.99 65.98 65.66"),
    (method("FLATQUANT", "RTN", "3-70B"), "62.12 84.97 83.95 78.73 84.28 80.03 79.01"),
    (method("QuaRot", "GPTQ", "3-70B"), "49.49 74.37 77.22 71.69 78.89 71.03 70.45"),
    (method("SpinQuant", "GPTQ", "3-70B"), "51.96 77.40 77.29 71.90 79.33 72.06 71.66"),
    (method("FLATQUANT", "GPTQ", "3-70B"), "61.95 84.47 83.87 77.99 83.95 79.24 78.58"),
], metric="accuracy", shots="0", direction="higher")
table(8, "Table 3", ppl + [dict(benchmark="Zero-shot QA", metric="average accuracy", shots="0", direction="higher")], [
    (dict(method="RTN"), "1266.60 936.41 30.99"),
    (dict(method="FLATQUANT / LT"), "8.50 13.51 66.82"),
    (dict(method="FLATQUANT / LT + PS"), "7.95 12.74 67.08"),
    (dict(method="FLATQUANT / LT + LCT"), "7.11 11.47 70.72"),
    (dict(method="FLATQUANT / LT + PS + LCT"), "6.98 11.13 71.23"),
], model="LLaMA-3-8B")
coverage("Main-body Tables 1–3. Checked the LT, PS and LCT checkmark alignment in the PDF. No KV width assigned from separate experiments. Excludes figures and appendices.")
