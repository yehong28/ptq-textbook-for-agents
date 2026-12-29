# LQER: Low-Rank Quantization Error Reconstruction for LLMs
fp = dict(method="FP16", weight_bits="16", activation_bits="16")
wiki = dict(benchmark="WikiText-2", metric="perplexity", direction="lower")
mx = dict(weight_bits="4", activation_bits="8", format="MXINT")
cal = "32 samples of 2048 tokens from SlimPajama excluding Wikipedia"
table(6, "Table 2", [dict(method="MXINT", **mx), dict(method="LQER", **mx),
                       dict(method="L2QER", calibration=cal, **mx), fp], [
    (dict(model="OPT-1.3B", metric="perplexity"), "16.42 15.28 15.02 14.63"),
    (dict(model="OPT-1.3B", metric="ΔPPL"), "+1.78 +0.65 +0.39 -"),
    (dict(model="LLaMA-7B", metric="perplexity"), "6.17 6.06 5.89 5.67"),
    (dict(model="LLaMA-7B", metric="ΔPPL"), "+0.50 +0.39 +0.22 -"),
], benchmark="WikiText-2", direction="lower")

names = "OPT-6.7B OPT-13B OPT-30B LLaMA-7B LLaMA-13B LLaMA-33B LLaMA-2-7B LLaMA-2-13B LLaMA-2-70B".split()
group = dict(weight_bits="4", format="INT4", group_size="128")
methods = [
    fp,
    dict(method="GPTQ", **group),
    dict(method="AWQ", **group),
    dict(method="L2QER-INT", calibration=cal, **group),
    dict(method="LLM.int4()", protocol="τ = 6.0", notes="FP16 weight storage, outlier submatrices cast for computation"),
    dict(method="OmniQuant",weight_bits="6",activation_bits="6",format="Per-channel weights, per-token activations"),
    dict(method="AQAS",weight_bits="4",activation_bits="8",format="Per-channel weights, per-token activations"),
    dict(method="L2QER-INT",activation_bits="8",calibration=cal, **group),
    dict(method="L2QER-MXINT",weight_bits="4",activation_bits="6",calibration=cal),
    dict(method="L2QER-MXINT",calibration=cal, **mx),
]
aggregate = "OPT, LLaMA and LLaMA-2 comparison"
cols = [dict(model=m, **wiki) for m in names] + [
    dict(model=aggregate, benchmark="WikiText-2", metric="average ΔPPL"),
    dict(model=aggregate, benchmark="Weight storage", metric="average weight bits", unit="bits"),
    dict(model=aggregate, benchmark="FPGA processing engine", metric="relative circuit area", unit="×"),
]
table(7, "Table 3", cols, [
    (dict(effective_bits="16", **methods[0]), "10.86 10.13 9.56 5.67 5.10 4.10 5.48 4.90 3.32 - 16 1"),
    (dict(effective_bits="4.1", **methods[1]), "11.39 10.31 9.63 6.12 5.21 4.24 5.69 4.98 3.51 0.22 4.1 13.99"),
    (dict(effective_bits="4.1", **methods[2]), "10.93 10.21 9.59 5.78 5.20 4.22 5.61 4.98 3.42 0.09 4.1 13.99"),
    (dict(effective_bits="4.3", **methods[3]), "10.99 10.24 9.57 5.89 5.20 4.24 5.58 4.96 3.42 0.11 4.3 1.34"),
    (dict(effective_bits="16", **methods[4]), "11.23 10.39 10.01 6.05 5.31 4.33 5.77 5.06 3.51 0.29 16 21.23"),
    (dict(effective_bits="6.0", **methods[5]), "10.96 10.21 9.62 5.96 5.28 4.38 5.87 5.14 3.72 0.20 6.0 0.39"),
    (dict(effective_bits="4.0", **methods[6]), "13.42 12.19 11.08 6.69 5.81 5.14 - - - 1.45 4.0 0.45"),
    (dict(effective_bits="4.1", **methods[7]), "11.10 10.38 9.72 6.09 5.31 4.35 5.85 5.10 3.51 0.25 4.1 0.33"),
    (dict(effective_bits="4.3", **methods[8]), "11.03 10.32 9.72 5.92 5.24 4.28 5.73 5.05 3.46 0.18 4.3 0.23"),
    (dict(effective_bits="4.3", **methods[9]), "11.00 10.27 9.69 5.89 5.21 4.25 5.69 5.02 3.44 0.15 4.3 0.33"),
], direction="lower")
tasks = "ARC easy, ARC challenge, LAMBADA, PIQA, OpenBookQA, BoolQ"
downstream = [dict(model=m,metric="average accuracy") for m in names]
downstream += [dict(model=aggregate,metric="average accuracy change")]
table(8, "Table 4", downstream, [
    (methods[0], "55.6 56.2 59.1 63.2 65.0 68.4 63.5 66.5 69.9 -"),
    (methods[1], "55.4 56.4 - 60.8 64.7 66.7 62.2 65.9 69.8 -0.9"),
    (methods[2], "55.3 56.4 58.9 62.5 64.8 68.0 62.9 65.9 69.9 -0.4"),
    (methods[4], "55.4 55.9 58.0 62.2 64.6 67.7 62.6 65.8 69.9 -0.7"),
    (dict(notes="Upper bound with FP16 substitutions on LAMBADA and OpenBookQA", **methods[5]), "- - - 58.4 59.2 61.0 - - - -6.0"),
    ({**methods[5], "method":"OmniQuant-r", "notes":"Replicated with official code and checkpoints"}, "55.4 56.1 58.6 47.0 48.2 49.9 47.2 49.4 58.6 -11.0"),
    (methods[7], "54.1 56.2 57.7 61.7 64.4 67.4 62.2 65.9 69.7 -1.0"),
    (methods[8], "54.7 56.2 58.5 62.7 64.9 67.8 63.0 65.8 69.9 -0.5"),
    (methods[9], "55.1 56.5 58.4 63.0 64.8 68.0 63.1 66.1 69.9 -0.3"),
], benchmark=tasks, direction="higher", unit="%")
table(8, "Table 5", [dict(metric=m) for m in ["length-controlled win rate","win rate"]], [
    (dict(model="LLaMA-2-7B-Chat"), "56.06 55.32"),
    (dict(model="LLaMA-2-13B-Chat"), "52.90 52.51"),
], method="L2QER", benchmark="AlpacaEval", protocol="AWQ reference", evaluator="GPT-4 Turbo", unit="%", direction="higher")
table(9, "Table 6", [dict(model=m,notes="Table 6 labels only model size") for m in ["7B","13B"]], [
    (fp,"5.67 5.10"),
    (dict(method="AWQ",weight_bits="2",group_size="128"),"2.6e5 2.8e5"),
    (dict(method="QuiP#",weight_bits="2",group_size="128"),"10.97 8.43"),
    (dict(method="OmniQuant",weight_bits="2",activation_bits="16",group_size="128"),"12.97 10.36"),
    (dict(method="L2QER",weight_bits="2",activation_bits="8",protocol="k=256",calibration=cal),"10.30 8.42"),
], **wiki)
coverage("All main-body numeric Tables 2–6. Table 1 surveys methods. Table 4 distinguishes the estimated OmniQuant upper bound and the replication. Table 6 labels only 7B and 13B. Supplementary individual tasks and figures excluded.")
