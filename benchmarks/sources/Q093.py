# BiE: Bi-Exponent Block Floating-Point for Large Language Models Quantization
def scheme(method,fmt):
    if method=="FP16":
        return dict(method=method, weight_bits="16", activation_bits="16", format="FP16")
    row = dict(method=method, weight_bits=fmt[1], activation_bits=fmt[3])
    if method.startswith("BiE") or method=="BFP":
        row.update(group_size="16", notes="Bit widths denote mantissas, 5-bit shared exponent")
    if method.startswith("BiE"):
        row.update(calibration="128 random samples from the Pile")
    return row
table(6, "Table 1", [dict(metric=m) for m in ["relative throughput","relative memory efficiency"]], [
    (scheme("FP16", "-"), "1.00 1.0"),
    (scheme("INT", "W8A8"), "1.46 2.0"),
    (scheme("INT", "W6A6"), "1.62 2.7"),
    (scheme("BFP", "W4A4"), "3.51 3.7"),
    (scheme("BFP", "W3A3"), "3.96 4.8"),
    (scheme("BiE", "W4A4"), "3.51 2.8"),
    (scheme("BiE", "W3A3"), "3.96 3.5"),
], model="Fixed-size PE array", benchmark="PE array relative to FP16", direction="higher", unit="×")
ppl = dict(benchmark="WikiText2", metric="perplexity", direction="lower")
harness = dict(evaluator="lm-evaluation-harness", shots="0")
table(7, "Table 2", [dict(model="OPT-"+m) for m in ["6.7B","13B","30B","66B"]], [
    (scheme("FP16", "/"), "10.64 9.91 9.33 9.12"),
    (scheme("SmoothQuant", "W8A8"), "11.33 12.79 9.35 9.62"),
    (scheme("SmoothQuant", "W6A6"), "13.16 13.75 82.54 3383.21"),
    (scheme("BFP", "W4A4"), "11.22 11.15 9.90 14.16"),
    (scheme("BiE (Ours)", "W4A4"), "10.93 10.39 9.37 9.82"),
    (scheme("BFP", "W3A3"), "14.61 13.85 13.83 137.72"),
    (scheme("BiE (Ours)", "W3A3"), "12.10 11.13 10.01 32.41"),
], **ppl, **harness)
tasks = ["LAMBADA","Arc easy","PIQA","COPA","QNLI","SST2"]
avg = dict(benchmark=", ".join(tasks), metric="average accuracy", direction="higher", unit="%")
cols = [dict(benchmark=b,metric="accuracy",direction="higher",unit="%") for b in tasks]+[avg]
table(8, "Table 3", cols, [
    (scheme("FP16", "/"), "71.45 70.03 77.64 82.00 51.78 66.51 69.90"),
    (scheme("SmoothQuant", "W8A8"), "71.71 69.61 77.75 84.00 52.52 66.63 70.37"),
    (scheme("SmoothQuant", "W6A6"), "0.54 41.29 57.94 66.00 51.44 58.26 45.91"),
    (scheme("BFP", "W4A4"), "61.25 68.18 76.28 85.00 54.09 66.51 68.55"),
    (scheme("BiE (Ours)", "W4A4"), "70.11 69.15 77.26 85.00 52.15 67.66 70.22"),
    (scheme("BFP", "W3A3"), "7.45 56.40 66.43 77.00 50.92 56.42 52.44"),
    (scheme("BiE (Ours)", "W3A3"), "65.11 68.14 75.84 81.00 52.19 61.12 67.23"),
], model="OPT-30B", **harness)
table(8, "Table 3", cols, [
    (scheme("FP16", "/"), "73.96 71.12 78.73 86.00 52.19 68.58 71.76"),
    (scheme("SmoothQuant", "W8A8"), "73.26 71.21 78.35 86.00 51.84 63.19 70.64"),
    (scheme("SmoothQuant", "W6A6"), "0.00 25.29 53.32 55.00 50.67 51.26 39.26"),
    (scheme("BFP", "W4A4"), "63.83 68.86 76.66 86.00 52.10 64.68 68.69"),
    (scheme("BiE (Ours)", "W4A4"), "72.50 70.58 77.26 85.00 51.95 70.07 71.23"),
    (scheme("BFP", "W3A3"), "3.22 36.49 55.44 61.00 51.09 52.98 43.37"),
    (scheme("BiE (Ours)", "W3A3"), "11.97 38.34 56.04 60.00 49.68 53.33 44.89"),
], model="OPT-66B", **harness)
table(8, "Table 4", [dict(model="OPT-"+m) for m in ["125m","350m","1.3B","2.7B"]], [
    (scheme("FP16", "/"), "27.50 21.76 14.38 12.18"),
    (scheme("BFP", "W4A4"), "30.17 23.82 16.38 13.06"),
    (scheme("BiE", "W4A4"), "28.20 22.34 15.28 12.54"),
    (scheme("BFP", "W3A3"), "52.76 47.58 55.67 27.83"),
    (scheme("BiE", "W3A3"), "34.54 27.10 19.85 15.39"),
], **ppl, **harness)
table(9, "Table 5", [dict(model="LLaMA-2-"+m,**metric) for metric in [avg,ppl] for m in ["7B","13B","70B"]], [
    (scheme("FP16", "/"), "76.16 77.50 81.62 6.73 5.95 4.51"),
    (scheme("SmoothQuant", "W8A8"), "75.12 77.47 80.35 6.93 5.94 4.56"),
    (scheme("SmoothQuant", "W6A6"), "66.07 67.51 76.96 10.38 8.28 5.73"),
    (scheme("BFP", "W4A4"), "68.65 71.20 80.24 7.69 6.74 4.69"),
    (scheme("BiE", "W4A4"), "72.83 75.90 80.21 7.00 6.16 4.61"),
    (scheme("BFP", "W3A3"), "42.28 43.52 73.05 20.86 14.70 5.78"),
    (scheme("BiE", "W3A3"), "50.00 63.25 77.24 8.92 7.86 5.21"),
], **harness)
coverage("All five main-body tables. Table 1 uses a fixed PE array and FP16 reference. Block formats include a separate shared exponent. Table 5 reports the accuracy average and perplexity in separate panels. Figures and appendices excluded.")
