# BidbgdJ7Vv  Under review as a conference paper at ICLR 2027

table(8, "Table 2", [
    {"weight_bits":"3","activation_bits":"16","protocol":"Per-channel","method":"GPTQ only"},
    {"weight_bits":"3","activation_bits":"16","protocol":"Per-channel","method":"Seq. CBQ"},
    {"weight_bits":"3","activation_bits":"16","protocol":"Per-channel","method":"ICBQ (ours)"},
    {"weight_bits":"2","activation_bits":"16","group_size":"128","method":"GPTQ only"},
    {"weight_bits":"2","activation_bits":"16","group_size":"128","method":"Seq. CBQ"},
    {"weight_bits":"2","activation_bits":"16","group_size":"128","method":"ICBQ (ours)"},
], [
    ({"model":"Mistral-7B"}, "10.26 10.37 10.32 18.08 14.67 14.20"),
    ({"model":"Llama-2-7B"}, "9.91 9.80 9.75 17.90 13.76 13.54"),
    ({"model":"Llama-2-13B"}, "8.09 8.19 8.18 11.80 10.92 10.82"),
    ({"model":"Llama-3.2-3B"}, "31.56 23.55 23.14 108.11 45.52 41.56"),
    ({"model":"Llama-3-8B"}, "38.60 24.04 23.52 111.39 44.68 38.68"),
    ({"model":"Qwen3-8B"}, "18.38 21.32 21.09 35.18 29.22 28.29"),
    ({"model":"Qwen3-14B"}, "15.12 17.54 17.51 20.76 22.53 22.21"),
],
    benchmark="C4",
    metric="Perplexity",
    direction="lower",
    split="test",
    notes="Weight-only GPTQ, without progressive block prefit.")

table(8, "Table 3", [
    {"benchmark":"C4","metric":"Perplexity","direction":"lower","method":"Seam revisit"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower","method":"No revisit"},
    {"benchmark":"Seven zero-shot tasks","metric":"Average accuracy","direction":"higher","shots":"0","method":"Seam revisit"},
    {"benchmark":"Seven zero-shot tasks","metric":"Average accuracy","direction":"higher","shots":"0","method":"No revisit"},
], [
    ({"model":"Mistral-7B"}, "16.8 16.95 0.5404 0.5442"),
    ({"model":"Llama-2-7B"}, "12.5 12.44 0.5533 0.5540"),
    ({"model":"Llama-2-13B"}, "10.09 10.05 0.6501 0.6218"),
    ({"model":"Llama-3.2-3B"}, "37.01 36.75 0.4857 0.4853"),
    ({"model":"Llama-3-8B"}, "42.32 43.10 0.5215 0.5217"),
    ({"model":"Qwen3-8B"}, "29.90 30.02 0.5513 0.5434"),
    ({"model":"Qwen3-14B"}, "24.67 24.51 0.6871 0.6087"),
],
    format="Ternary DBF",
    calibration="C4")

coverage("Tables 2 and 3 compare GPTQ refinement schedules and the seam revisit ablation. Table 1 and task breakdowns are excluded.")
