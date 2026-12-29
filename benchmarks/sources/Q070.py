# BiLLM: Pushing the Limit of Post-Training Quantization for LLMs
def models(family, sizes):
    return [dict(model=family+"-"+s) for s in sizes.split()]

avg = dict(benchmark="Structural search and residual binarization", metric="average weight bit width", direction="lower", unit="bits")
for family, sizes, scores in [
    ("OPT", "7B 13B 30B 66B", "1.10 1.12 1.12 1.13"),
    ("LLaMA", "7B 13B 30B 65B", "1.09 1.09 1.10 1.10"),
    ("LLaMA2", "7B 13B 70B", "1.07 1.08 1.09"),
]:
    table(6, "Table 1", models(family, sizes), [(dict(method="BiLLM"), scores)], **avg)

ppl = dict(metric="perplexity", direction="lower")
wiki = dict(benchmark="WikiText-2", **ppl)
table(7, "Table 2", models("OPT", "1.3B 2.7B 6.7B 13B 30B 66B"), [
    (dict(method="Full Precision", weight_bits="16.00"), "14.62 12.47 10.86 10.13 9.56 9.34"),
    (dict(method="RTN", weight_bits="3.00", protocol="Layer-wise"), "13337.38 15594.72 5797.32 3357.01 1566.00 6126.09"),
    (dict(method="GPTQ", weight_bits="3.00", protocol="Block size 128"), "20.97 16.88 14.86 11.61 10.27 10.51"),
    (dict(method="RTN", weight_bits="2.00", protocol="Layer-wise"), "11272.65 9505.76 28363.14 194086.78 169616.47 1165864.25"),
    (dict(method="GPTQ", weight_bits="2.00", protocol="Block size 128"), "115.17 61.59 50.19 21.36 15.71 82.10"),
    (dict(method="RTN", weight_bits="1.00", protocol="Layer-wise"), "17165.72 36516.69 11550.91 6986.35 6485.99 184796.30"),
    (dict(method="GPTQ", weight_bits="1.00", protocol="Block size 128"), "14884.73 14144.58 10622.81 15196.96 12478.37 13106.45"),
    (dict(method="PB-LLM", effective_bits="1.70", protocol="Block size 128", mixed_precision="10% salient weights"), "265.52 124.35 105.16 81.92 25.14 29.09"),
    (dict(method="BiLLM", effective_bits="1.11", protocol="Block size 128", notes="Family average bit width"), "69.97 49.55 35.36 18.82 12.71 12.06"),
], **wiki)
table(8, "Table 3", models("LLaMA", "7B 13B 30B 65B"), [
    (dict(method="Full Precision", weight_bits="16.00"), "5.68 5.09 4.10 3.53"),
    (dict(method="RTN", weight_bits="2.00", protocol="Layer-wise"), "106767.34 57409.93 26704.36 19832.87"),
    (dict(method="GPTQ", weight_bits="2.00", protocol="Block size 128"), "152.31 20.44 13.01 8.78"),
    (dict(method="RTN", weight_bits="1.00", protocol="Layer-wise"), "168388.00 1412020.25 14681.76 65253.24"),
    (dict(method="GPTQ", weight_bits="1.00", protocol="Block size 128"), "267001.72 113894.12 67093.73 25082.88"),
    (dict(method="PB-LLM", effective_bits="1.70", protocol="Block size 128", mixed_precision="10% salient weights"), "102.36 36.60 33.67 12.53"),
    (dict(method="BiLLM", effective_bits="1.09", protocol="Block size 128", notes="Family average bit width"), "35.04 15.14 10.52 8.49"),
], **wiki)
table(8, "Table 3", models("LLaMA2", "7B 13B 70B"), [
    (dict(method="Full Precision", weight_bits="16.00"), "5.47 4.88 3.32"),
    (dict(method="RTN", weight_bits="2.00", protocol="Layer-wise"), "17788.93 51145.61 26066.13"),
    (dict(method="GPTQ", weight_bits="2.00", protocol="Block size 128"), "60.45 19.70 9.12"),
    (dict(method="RTN", weight_bits="1.00", protocol="Layer-wise"), "157058.34 47902.32 160389.91"),
    (dict(method="GPTQ", weight_bits="1.00", protocol="Block size 128"), "115905.67 9387.80 74395.42"),
    (dict(method="PB-LLM", effective_bits="1.70", protocol="Block size 128", mixed_precision="10% salient weights"), "69.20 151.09 28.37"),
    (dict(method="BiLLM", effective_bits="1.08", protocol="Block size 128", notes="Family average bit width"), "32.48 16.77 8.41"),
], **wiki)
table(8, "Table 4", [dict(benchmark=b) for b in ["WikiText-2","PTB","C4"]], [
    (dict(model="Vicuna-7B", method="GPTQ", weight_bits="2.00"), "109.56 6227.73 64.28"),
    (dict(model="Vicuna-7B", method="PB-LLM", effective_bits="1.70"), "68.01 477.52 67.23"),
    (dict(model="Vicuna-7B", method="BiLLM", effective_bits="1.08"), "33.00 332.17 36.24"),
    (dict(model="Vicuna-13B", method="GPTQ", weight_bits="2.00"), "41.75 465.94 40.57"),
    (dict(model="Vicuna-13B", method="PB-LLM", effective_bits="1.70"), "362.17 772.44 346.16"),
    (dict(model="Vicuna-13B", method="BiLLM", effective_bits="1.08"), "36.57 300.31 28.76"),
], protocol="Block size 128", **ppl)
table(9, "Table 5", [dict(model=m) for m in "LLaMA-7B LLaMA2-7B LLaMA-13B LLaMA2-13B LLaMA-30B LLaMA-65B LLaMA-70B".split()], [
    (dict(method="FP16", weight_bits="16"), "13.5 13.5 24.2 25.0 60.5 121.0 129.3"),
    (dict(method="BiLLM"), "1.5 1.6 2.7 2.8 6.1 14.8 15.4"),
], benchmark="LLaMA model storage", metric="model size", unit="GB", direction="lower")

mem = dict(benchmark="Memory relative to FP16", metric="memory occupancy", direction="lower", unit="%")
table(9, "Table 6", [
    dict(benchmark="OPT-30B weight compression", metric="average weight bit width", direction="lower", unit="bits"),
    mem, wiki,
], [
    (dict(method="BiLLM", effective_bits="1.11"), "1.11 9.70 12.71"),
    (dict(method="PB-LLM (10%)", effective_bits="1.7"), "1.7 16.50 25.14"),
    (dict(method="GPTQ", weight_bits="2"), "2 13.30 15.71"),
], model="OPT-30B")
table(9, "Table 7", models("OPT", "1.3B 2.7B 6.7B 13B 30B"), [
    (dict(method="BiLLM"), "9.40 9.50 9.30 9.70 9.70"),
    (dict(method="GPTQ-2bit", weight_bits="2"), "13.30 13.30 13.30 13.30 13.30"),
], **mem)
coverage("All main-body Tables 1–7. Omitted nonexistent LLaMA2-30B cells. Preserved the printed OPT 7B heading in Table 1 and LLaMA-70B in Table 5, where the nearby prose describes LLaMA2-70B. The block size denotes the processing block. Figures and appendix tables excluded.")
