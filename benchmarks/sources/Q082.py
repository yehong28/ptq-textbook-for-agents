# QuIP$#$: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks
llama1 = ["Llama 1-"+size for size in ["7B","13B","30B","65B"]]
llama2 = ["Llama 2-"+size for size in ["7B","13B","70B"]]
ppl = dict(metric="perplexity", direction="lower")
ctx = dict(protocol="Context length 4096", **ppl)
corpora = ["WikiText-2", "C4"]
table(5, "Table 1", [dict(model=m) for m in llama2], [
    (dict(method="QuIP# Hadamard"), "8.22 6.06 4.16"),
    (dict(method="QuIP# Fourier"), "8.30 6.08 4.17"),
], benchmark="WikiText-2", training="No fine-tuning", weight_bits="2", **ctx)

def config(method,bits):
    row = dict(method=method)
    if method=="AQLM":
        row.update(effective_bits=bits, notes="Reported from AQLM")
    else:
        row["weight_bits"] = bits
    if method in ("OMNIQ", "AWQ"):
        row.update(activation_bits="16", notes="Reported from OmniQuant")
    if "NO FT" in method or "NO E8" in method:
        row["training"] = "No fine-tuning"
    if "NO E8" in method:
        row["format"] = "No lattice codebooks"
    return row

table(8, "Table 2", [dict(model=m, benchmark=b) for b in corpora for m in llama1+llama2], [
    (config("FP16", "16"), "5.68 5.09 4.10 3.53 5.47 4.88 3.32 7.08 6.61 5.98 5.62 6.97 6.47 5.52"),
    (config("AWQ", "4"), "6.08 5.34 4.39 3.76 6.15 5.12 - 7.52 6.86 6.17 5.77 7.68 6.74 -"),
    (config("OMNIQ", "4"), "5.86 5.21 4.25 3.71 5.74 5.02 3.47 7.34 6.76 6.11 5.73 7.35 6.65 5.65"),
    (config("QuIP# NO FT & NO E8", "4"), "5.83 5.20 4.23 3.63 5.66 5.00 3.42 7.25 6.70 6.06 5.68 7.17 6.59 5.59"),
    (config("QuIP#", "4"), "5.76 5.17 4.18 3.60 5.56 4.95 3.38 7.18 6.67 6.03 5.66 7.07 6.54 5.56"),
    (config("AWQ", "3"), "11.9 7.45 10.0 5.21 24.0 10.5 - 13.3 9.13 12.7 7.11 23.9 13.1 -"),
    (config("OMNIQ", "3"), "6.49 5.68 4.74 4.04 6.58 5.58 3.92 8.19 7.32 6.57 6.07 8.65 7.44 6.06"),
    (config("QuIP# NO FT & NO E8", "3"), "6.29 5.52 4.54 3.91 6.19 5.34 3.71 7.82 6.98 6.29 5.86 7.85 6.98 5.78"),
    (config("QuIP#", "3"), "5.98 5.31 4.36 3.78 5.79 5.10 3.56 7.39 6.83 6.17 5.77 7.32 6.72 5.67"),
    (config("OMNIQ", "2"), "15.5 13.2 8.71 7.58 37.4 17.2 7.81 24.9 18.3 13.9 10.8 90.6 26.8 12.3"),
    (config("QuIP# NO FT & NO E8", "2"), "9.95 7.18 5.80 5.02 12.3 7.60 4.87 11.7 8.67 7.55 6.83 14.8 9.57 6.82"),
    (config("QuIP#", "2"), "6.86 5.97 5.02 4.36 6.66 5.74 4.16 8.36 7.48 6.71 6.19 8.35 7.45 6.12"),
], protocol="Context length 2048", **ppl)

# Each model panel begins with the bit value printed in that column.
def panels(data,models,width):
    rows = []
    for method,line in data:
        values = line.split()
        assert len(values) == len(models)*(width+1)
        for j,model in enumerate(models):
            start = j*(width+1)
            bits = values[start]
            rows.append((dict(model=model, **config(method,bits)), values[start+1:start+1+width]))
    return rows

accuracy = [
    ("FP16", "16 51.1 77.7 81.1 77.0 16 45.6 73.3 73.5 69.6 16 40.0 69.3 78.5 67.3"),
    ("OMNIQ", "4 49.8 77.9 80.7 75.8 4 43.1 70.2 78.4 67.8 4 37.9 67.8 77.1 67.0"),
    ("QuIP", "4 47.0 74.3 80.3 76.0 4 44.9 73.3 79.0 69.7 4 - - - -"),
    ("AQLM", "4.07 51.0 78.1 81.4 76.9 3.94 43.9 72.2 78.6 70.4 4.04 40.3 68.9 77.7 67.3"),
    ("QuIP#", "4 50.6 78.1 81.4 77.1 4 45.5 73.9 78.9 69.9 4 40.5 69.1 78.4 67.6"),
    ("OMNIQ", "3 47.6 75.7 79.7 73.5 3 42.0 69.0 77.7 65.9 3 35.3 62.6 73.6 63.6"),
    ("QuIP", "3 46.3 73.2 80.0 74.6 3 41.5 70.4 76.9 69.9 3 - - - -"),
    ("AQLM", "3.01 50.0 77.6 81.3 77.2 3.03 43.6 73.5 77.8 67.6 3.04 38.7 67.8 76.6 68.4"),
    ("QuIP#", "3 50.9 77.7 81.4 76.4 3 44.0 72.5 78.4 69.1 3 39.2 68.4 77.3 66.5"),
    ("OMNIQ", "2 28.7 55.4 68.8 53.2 2 23.0 44.4 62.6 52.6 2 21.6 35.2 57.5 51.5"),
    ("QuIP", "2 34.0 62.2 74.8 67.5 2 23.5 45.2 62.0 52.8 2 19.4 26.0 54.6 51.8"),
    ("AQLM", "2.07 47.9 77.7 80.4 75.9 1.97 38.5 67.0 75.1 69.5 2.02 33.6 62.8 73.5 64.6"),
    ("QuIP#", "2 48.7 77.3 80.3 75.9 2 39.5 69.3 77.3 67.7 2 34.6 64.6 75.1 64.9"),
]
table(8, "Table 3", [dict(benchmark=b) for b in ["ARCC","ARCE","PIQA","WINO"]],
      panels(accuracy, llama2[::-1], 4), metric="acc", shots="0", evaluator="LM Eval",
      protocol="Unnormalized accuracy", direction="higher", unit="%")

perplexities = [
    ("FP16", "16 5.12 6.63 16 4.57 6.05 16 3.12 4.97"),
    ("QuIP#", "4 5.19 6.75 4 4.63 6.13 4 3.18 5.02"),
    ("QuIP# NO FT", "4 5.22 6.79 4 4.65 6.15 4 3.18 5.02"),
    ("QuIP# NO E8", "4 5.29 6.86 4 4.68 6.20 4 3.22 5.05"),
    ("QuIP", "4 - - 4 4.76 6.29 4 3.58 5.38"),
    ("AQLM", "4.04 5.21 6.74 3.94 4.64 6.14 4.07 3.17 5.01"),
    ("QuIP#", "3 5.41 7.04 3 4.78 6.35 3 3.35 5.15"),
    ("QuIP# NO FT", "3 5.60 7.34 3 4.90 6.50 3 3.41 5.20"),
    ("QuIP# NO E8", "3 5.77 7.61 3 4.99 6.65 3 3.48 5.28"),
    ("QuIP", "3 - - 3 5.12 6.79 3 3.87 5.67"),
    ("AQLM", "3.04 5.46 7.10 3.03 4.83 6.37 3.01 3.36 5.17"),
    ("QuIP#", "2 6.19 8.16 2 5.35 7.20 2 3.91 5.71"),
    ("QuIP# NO FT", "2 8.22 11.0 2 6.06 8.07 2 4.16 6.01"),
    ("QuIP# NO E8", "2 11.2 14.5 2 7.04 9.37 2 4.58 6.51"),
    ("QuIP", "2 - - 2 13.5 16.2 2 5.90 8.17"),
    ("AQLM", "2.02 6.93 8.84 1.97 5.70 7.59 2.07 3.94 5.72"),
]
table(9, "Table 4", [dict(benchmark=b) for b in corpora],
      panels(perplexities, llama2, 2), **ctx)

gen = dict(benchmark="Generation", hardware="NVIDIA RTX 4090", direction="higher")
speed = dict(metric="throughput", unit="tokens/s")
bw = dict(metric="peak memory bandwidth utilization", unit="%")
table(9, "Table 5", [dict(weight_bits=b, **m) for b in ["2","4"] for m in [speed,bw]], [
    (dict(model="Llama 2-7B"), "170.50 29.60 117.73 40.87"),
    (dict(model="Llama 2-13B"), "104.83 33.80 71.09 45.84"),
    (dict(model="Llama 1-30B"), "51.60 38.39 32.50 48.36"),
    (dict(model="Llama 2-70B"), "32.74 56.84 OOM OOM"),
], method="QuIP#", evaluator="FlashAttention Llama implementation", **gen)
table(9, "Table 6", [dict(model=m) for m in [llama2[0],llama2[2]]], [
    (dict(method="FP16", weight_bits="16"), "33.1 OOM"),
    (dict(method="AQLM", weight_bits="2"), "20.6 8.27"),
    (dict(method="QuIP#", weight_bits="2"), "106.3 25.9"),
], evaluator="HuggingFace Llama implementation", **gen, **speed)
coverage("All six main-body tables including ablations and both generation implementations. The model panels run in opposite orders in Tables 3 and 4. Table 4 NO E8 also disables fine-tuning per section 6.4. Dashes and OOM retained. Figures and appendix results excluded.")
