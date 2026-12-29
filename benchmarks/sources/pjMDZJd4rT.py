# SSDi8: Accurate and Efficient 8-bit Quantization for State Space Duality
tasks = "LAMBADA HellaSwag PIQA ARC-E ARC-C WinoGrande Average".split()
zero = dict(metric="accuracy", unit="%", direction="higher", shots="0")
fp = dict(method="FP16", weight_bits="16", activation_bits="16")
def q(m, b):
    return dict(method=m, weight_bits=b, activation_bits="8")

table(7, "Table 2", [dict(benchmark=b) for b in tasks], [
    (fp, "65.6 59.9 73.3 64.1 33.3 60.8 59.5"),
    (q("Quamba", "8"), "49.8 58.5 71.2 61.9 32.1 58.1 55.2"),
    (q("Quamba2", "8"), "62.0 59.2 72.5 63.4 32.7 60.0 58.3"),
    (q("Quamba2", "4"), "61.0 58.8 72.4 62.7 32.6 59.1 57.7"),
    (q("SSDi8", "8"), "64.7 59.7 72.7 64.0 32.8 60.9 59.1"),
    (q("SSDi8", "4"), "63.6 59.2 72.7 63.5 33.5 60.4 58.8"),
], model="Mamba-2-1.3B", **zero)
table(7, "Table 2", [dict(benchmark=b) for b in tasks], [
    (fp, "69.5 66.6 76.4 69.5 36.4 64.2 63.8"),
    (q("Quamba", "8"), "52.4 60.4 71.6 62.9 33.7 58.0 56.5"),
    (q("Quamba2", "8"), "66.1 65.5 74.4 68.4 37.1 63.7 62.5"),
    (q("Quamba2", "4"), "65.6 65.1 74.7 68.1 36.1 62.8 62.1"),
    (q("SSDi8", "8"), "68.3 66.2 75.6 69.0 36.8 63.4 63.2"),
    (q("SSDi8", "4"), "67.4 65.3 75.6 68.9 35.2 63.5 62.6"),
], model="Mamba-2-2.7B", **zero)
table(7, "Table 2", [dict(benchmark=b) for b in tasks], [
    (fp, "70.9 77.7 79.7 76.0 48.0 72.0 70.7"),
    (q("Quamba", "8"), "54.0 74.6 77.1 73.5 44.2 65.5 64.8"),
    (q("Quamba2", "8"), "69.8 77.8 79.1 75.9 46.9 69.0 69.8"),
    (q("Quamba2", "4"), "68.8 77.1 79.1 75.0 46.0 68.7 69.1"),
    (q("SSDi8", "8"), "70.4 77.2 79.6 75.5 47.2 71.2 70.2"),
    (q("SSDi8", "4"), "69.9 76.5 79.1 75.4 46.2 70.6 69.6"),
], model="Mamba-2-8B", **zero)

table(8, "Table 3", [dict(model="Mamba-2-" + m) for m in ("1.3B", "2.7B", "8B")], [
    (fp, "10.42 9.06 7.25"),
    (q("HAD", "8"), "11.31 11.42 8.57"),
    (q("HAD", "4"), "11.63 11.85 8.79"),
    (q("Quamba2", "8"), "10.80 9.32 7.79"),
    (q("Quamba2", "4"), "11.08 9.54 7.94"),
    (q("SSDi8", "8"), "10.63 9.22 7.49"),
    (q("SSDi8", "4"), "10.92 9.43 7.62"),
], benchmark="WikiText2", metric="perplexity", direction="lower", protocol="L=2048")

table(9, "Table 4", [dict(protocol="Batch 16, length " + l) for l in ("256", "512", "1024", "2048")], [
    (q("Quamba2","4"), "55.30 76.10 134.40 262.90"),
    (q("SSDi8","4"), "44.71 68.00 127.51 240.54"),
    (q("Quamba2","8"), "51.03 70.95 139.10 249.29"),
    (q("SSDi8","8"), "41.30 60.49 114.36 217.69"),
], hardware="Orin NX 16G", benchmark="SSD execution", metric="latency", unit="ms", direction="lower", model="Mamba-2-2.7B")
table(10, "Table 7", [dict(zero, benchmark=tasks[i]) for i in (5,2,4,3,1,0,6)] + [
    dict(benchmark=None, metric="perplexity", notes="Corpus unspecified in Table 7"),
    dict(benchmark="SSD execution", metric="latency", unit="ms"),
    dict(benchmark="Forward pass", metric="latency", unit="ms")
], [
    (fp, "73.8 80.9 55.8 81.4 80.6 66.2 73.1 8.42 19.834 109.873"),
    (dict(method="SSDi8", mixed_precision="INT8 on SSD path only, other modules FP16"), "73.5 80.7 55.9 81.5 80.6 66.3 73.0 8.65 9.156 98.904"),
], direction="lower", model="Nemotron-H-8B-Reasoning")
coverage("Main Tables 2–4 and 7. Table 2 uses the printed 62.6 average for SSDi8 W4A8 2.7B. Internal ablations, setup tables, plots and appendix omitted.")
