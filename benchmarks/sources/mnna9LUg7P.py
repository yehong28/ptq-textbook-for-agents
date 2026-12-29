# Quamba: A Post-Training Quantization Recipe for Selective State Space Models
fp = dict(method="FP16", format="FP16", weight_bits="16", activation_bits="16")
w8 = dict(weight_bits="8", activation_bits="8")
latency = [dict(hardware=h, metric=m) for h in ("NVIDIA A5000", "Orin Nano 8G") for m in ("generation", "prefill L=512", "prefill L=1024", "prefill L=2048")]
table(9, "Table 1", latency, [
    (fp, "9.86 61.19 102.29 184.16 103.56 730.16 1634.08 2756.28"),
    (dict(method="Mamba-SmQ"), "6.81 43.85 79.09 151.56 56.53 572.36 1123.91 2239.63"),
    (dict(method="Mamba-Had"), "10.46 56.87 103.98 199.83 67.76 746.31 1453.91 2892.95"),
    (dict(method="Quamba"), "8.12 48.24 84.84 165.13 60.17 607.25 1181.09 2354.85"),
], model="Mamba-2.8B", benchmark="Latency profiling", direction="lower", unit="ms", **w8)
tasks = ["LAMBADA", "HellaSwag", "PIQA", "ARC-E", "ARC-C", "WinoGrande"]
zero = dict(shots="0", metric="accuracy", unit="%", direction="higher")
table(9, "Table 2", [dict(benchmark=b) for b in tasks] + [dict(benchmark=", ".join(tasks), metric="average accuracy")], [
    (dict(fp, model="Pythia-1.4B"), "62.0 41.8 72.0 61.7 27.4 56.5 53.6"),
    (dict(method="SmQ", model="Pythia-1.4B"), "19.6 37.6 66.9 53.8 25.2 55.3 43.1"),
    (dict(fp, model="Pythia-2.8B"), "65.2 59.4 74.1 63.5 30.0 58.5 58.4"),
    (dict(method="SmQ", model="Pythia-2.8B"), "59.7 58.4 73.2 62.1 28.4 57.1 56.5"),
    (dict(fp, model="Mamba-1.4B"), "64.9 59.1 74.2 65.5 32.8 61.5 59.7"),
    (dict(method="Mamba-PTQ", model="Mamba-1.4B"), "55.4 43.8 70.2 - - 54.3 -"),
    (dict(method="Mamba-SmQ", model="Mamba-1.4B"), "50.8 56.9 71.9 61.8 31.4 57.5 55.1"),
    (dict(method="Mamba-Had", model="Mamba-1.4B"), "63.1 58.7 72.6 64.1 32.1 58.1 58.1"),
    (dict(method="Quamba", model="Mamba-1.4B"), "62.6 58.4 72.7 64.5 33.4 58.6 58.4"),
    (dict(method="Quamba-O", model="Mamba-1.4B"), "63.8 58.8 73.7 64.3 32.3 57.6 58.4"),
    (dict(fp, model="Mamba-2.8B"), "69.1 65.9 75.6 69.2 35.8 63.0 63.1"),
    (dict(method="Mamba-PTQ", model="Mamba-2.8B"), "51.4 47.6 70.2 - - 57.6 -"),
    (dict(method="Mamba-SmQ", model="Mamba-2.8B"), "46.6 62.8 73.3 66.5 35.0 59.8 57.3"),
    (dict(method="Mamba-Had", model="Mamba-2.8B"), "65.9 65.6 74.3 68.6 36.8 63.3 62.4"),
    (dict(method="Quamba", model="Mamba-2.8B"), "65.9 65.3 73.9 68.7 36.5 62.9 62.2"),
    (dict(method="Quamba-O", model="Mamba-2.8B"), "66.9 65.6 74.6 68.9 35.9 63.0 62.5"),
], **w8, **zero)
table(10, "Table 3", [dict(benchmark="LAMBADA OpenAI")], [
    (dict(method="FP16 / FP16 / FP16"), "74.0"),
    (dict(method="LLM.int8 / FP16 / LLM.int8"), "73.9"),
    (dict(method="SmQ / FP16 / LLM.int8"), "70.6"),
    (dict(method="LLM.int8 / LLM.int8 / LLM.int8"), "fail"),
    (dict(method="SmQ / Quamba / LLM.int8"), "68.7"),
    (dict(method="LLM.int8 / Quamba / LLM.int8"), "72.9"),
], model="Jamba-52B", protocol="Self-attention / Mamba / MoE", **zero)
sizes = [dict(model="Mamba-" + s) for s in ["130M", "370M", "1.4B", "2.8B"]]
table(10, "Table 4", sizes, [
    (fp, "44.7 51.6 59.7 63.0"),
    (dict(method="W8A8"), "37.4 40.6 42.1 45.9"),
    (dict(method="+ In Per."), "38.7 41.9 47.4 48.5"),
    (dict(method="+ Out Had."), "41.8 47.8 50.8 56.4"),
    (dict(method="Quamba"), "43.5 49.0 58.4 62.2"),
], benchmark=", ".join(tasks), **w8, **dict(zero, metric="average accuracy"))
table(10, "Table 5", sizes, [
    (dict(method="Quamba", protocol="p=99"), "10.8 20.4 44.4 58.9"),
    (dict(method="Quamba", protocol="p=99.9"), "36.4 44.7 60.6 66.5"),
    (dict(method="Quamba", protocol="p=99.99"), "40.0 49.9 62.6 66.3"),
    (dict(method="Quamba", protocol="p=99.999"), "40.6 50.3 60.4 65.5"),
    (dict(method="Quamba-O"), "40.7 53.2 63.8 66.9"),
], benchmark="LAMBADA", **w8, **zero)
coverage("Main Tables 1–5 covering raw timings and task accuracy. The Jamba failure is verbatim. Table 4 uses its own 63.0 FP16 entry. Size and reduction rows, figures and appendix excluded.")
