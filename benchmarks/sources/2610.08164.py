# 2610.08164  Align, Then Correct: Training-Free Two-Stage Low-Rank Compensation for

table(6, "Table 1", [
    {"model":"Qwen3-8B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3-8B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3-8B","benchmark":"Seven CSQA tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Qwen3-4B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3-4B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3-4B","benchmark":"Seven CSQA tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"FP16","weight_bits":"16"}, "9.73 15.24 69.38 13.64 19.84 66.73"),
    ({"method":"QuIP#","weight_bits":"2"}, "12.43 19.19 62.81 21.11 29.21 57.47"),
    ({"method":"QuIP# + EoRA","weight_bits":"2"}, "12.20 18.98 63.03 20.92 27.71 58.69"),
    ({"method":"QuIP# + QERA","weight_bits":"2"}, "12.22 18.97 63.06 20.91 27.67 58.63"),
    ({"method":"QuIP# + ProjQ","weight_bits":"2"}, "12.15 18.91 63.07 21.16 27.81 58.41"),
    ({"method":"QuIP# + LQ-LoRA","weight_bits":"2"}, "11.62 17.95 64.29 16.75 23.34 59.66"),
    ({"method":"QuIP# + Ours","weight_bits":"2"}, "10.26 17.17 64.51 13.22 21.36 60.05"),
],
    calibration="WikiText-2",
    notes="Sequence length 2048 for perplexity. C4 is held out.")

table(6, "Table 2", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"benchmark":"Seven CSQA tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"FP16","weight_bits":"16"}, "9.73 15.24 69.38"),
],
    calibration="WikiText-2",
    notes="Sequence length 2048 for perplexity. C4 is held out.",
    model="Qwen3-8B")

table(6, "Table 2", [
    {"weight_bits":"3","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"weight_bits":"3","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"weight_bits":"3","benchmark":"Seven CSQA tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"weight_bits":"4","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"weight_bits":"4","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"weight_bits":"4","benchmark":"Seven CSQA tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"QuIP#"}, "10.48 16.30 68.10 9.99 15.54 68.83"),
    ({"method":"QuIP# + EoRA"}, "10.37 16.22 68.54 9.94 15.53 68.76"),
    ({"method":"QuIP# + QERA"}, "10.38 16.21 68.55 9.95 15.53 68.91"),
    ({"method":"QuIP# + ProjQ"}, "10.36 16.21 68.49 9.96 15.55 68.84"),
    ({"method":"QuIP# + LQ-LoRA"}, "10.24 15.90 68.22 9.87 15.46 69.00"),
    ({"method":"QuIP# + Ours"}, "8.54 14.56 69.11 8.22 14.15 69.41"),
],
    calibration="WikiText-2",
    notes="Sequence length 2048 for perplexity. C4 is held out.",
    model="Qwen3-8B")

table(6, "Table 3", [
    {"benchmark":"Seven CSQA tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"RTN"}, "56.26"),
    ({"method":"RTN + EoRA"}, "62.26"),
    ({"method":"RTN + QERA"}, "62.29"),
    ({"method":"RTN + ProjQ"}, "62.16"),
    ({"method":"RTN + LQ-LoRA"}, "61.45"),
    ({"method":"RTN + Ours"}, "62.50"),
],
    model="LLaMA-3.1-8B",
    weight_bits="3",
    group_size="128")

table(7, "Table 4", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"benchmark":"Seven CSQA tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"Sym without output Fisher"}, "12.34 19.13 62.79"),
    ({"method":"Asym without output Fisher"}, "12.50 19.33 63.22"),
    ({"method":"Sym with output Fisher"}, "12.26 19.04 62.92"),
    ({"method":"Asym with output Fisher"}, "10.26 17.17 64.51"),
],
    calibration="WikiText-2",
    notes="Sequence length 2048 for perplexity. C4 is held out.",
    model="Qwen3-8B",
    weight_bits="2",
    format="QuIP#")

table(7, "Table 5", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"benchmark":"Seven CSQA tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"S1-only"}, "12.48 19.33 63.28"),
    ({"method":"S2-only"}, "12.81 19.87 62.67"),
    ({"method":"S2 →S1"}, "12.55 19.31 63.21"),
    ({"method":"S1 →S2 (ours)"}, "10.26 17.17 64.51"),
],
    calibration="WikiText-2",
    notes="Sequence length 2048 for perplexity. C4 is held out.",
    model="Qwen3-8B",
    weight_bits="2",
    format="QuIP#",
    protocol="Rank 64, 128×2048 calibration tokens")

coverage("Tables 1–5 cover QuIP# across sizes and bits, RTN transfer and both stage ablations. The repeated FP16 control in Table 2 is recorded once. Per-task appendices are excluded.")
