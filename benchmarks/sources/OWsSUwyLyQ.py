# OWsSUwyLyQ  Under review as a conference paper at ICLR 2027

table(8, "Table 1", [
    {"benchmark":"AIME25","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GPQA-Diamond","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MATH-500","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"HumanEval","metric":"Score","unit":"%","direction":"higher"},
], [
    ({"method":"BF16","effective_bits":"16.00"}, "93.33 77.27 97.40 95.22 93.29"),
    ({"method":"KVarN INT3","effective_bits":"4.67"}, "90.00 73.23 98.20 95.60 92.07"),
    ({"method":"QuaRot INT2","effective_bits":"3.78"}, "86.67 69.19 98.20 94.09 86.59"),
    ({"method":"OSCAR INT2","effective_bits":"3.78"}, "87.78 72.06 97.40 95.75 94.31"),
    ({"method":"RAQ-MLA","effective_bits":"2.47"}, "92.22 75.25 97.67 96.08 94.92"),
],
    model="GLM-4.7-Flash",
    notes="BPE is effective bits per cached element.")

table(8, "Table 1", [
    {"benchmark":"AIME25","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GPQA-Diamond","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MATH-500","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"HumanEval","metric":"Score","unit":"%","direction":"higher"},
], [
    ({"method":"BF16","effective_bits":"16.00"}, "90.00 86.87 97.80 97.50 99.39"),
    ({"method":"QuaRot INT2","effective_bits":"3.78"}, "86.67 78.28 98.20 97.80 96.34"),
    ({"method":"OSCAR INT2","effective_bits":"3.78"}, "93.33 85.86 98.60 97.62 98.58"),
    ({"method":"RAQ-MLA","effective_bits":"2.50"}, "92.22 84.85 97.80 97.90 98.78"),
],
    model="GLM-5.2-FP8",
    notes="BPE is effective bits per cached element.")

table(8, "Table 1", [
    {"benchmark":"ARC-Challenge","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MATH-500","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"HumanEval","metric":"Score","unit":"%","direction":"higher"},
], [
    ({"method":"BF16","effective_bits":"16.00"}, "52.22 52.56 63.20 85.14 64.02"),
    ({"method":"QuaRot INT2","effective_bits":"3.78"}, "45.14 33.13 32.20 59.29 44.51"),
    ({"method":"OSCAR INT2","effective_bits":"3.78"}, "50.77 48.04 57.13 80.42 69.21"),
    ({"method":"RAQ-MLA","effective_bits":"2.47"}, "51.79 52.67 61.80 83.85 67.27"),
],
    model="Moonlight-16B-A3B-Instruct",
    notes="BPE is effective bits per cached element.")

table(8, "Table 1", [
    {"benchmark":"ARC-Challenge","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MATH-500","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"HumanEval","metric":"Score","unit":"%","direction":"higher"},
], [
    ({"method":"BF16","effective_bits":"16.00"}, "69.97 75.30 58.00 84.91 78.05"),
    ({"method":"QuaRot INT2","effective_bits":"3.78"}, "60.67 68.39 51.80 75.28 70.73"),
    ({"method":"OSCAR INT2","effective_bits":"3.78"}, "68.69 74.54 61.13 82.74 79.68"),
    ({"method":"RAQ-MLA","effective_bits":"2.47"}, "68.60 74.54 60.60 83.52 78.25"),
],
    model="DeepSeek-Coder-V2-Lite-Instruct",
    notes="BPE is effective bits per cached element.")

table(8, "Table 2", [
    {"benchmark":"RULER-NIAH","metric":"Average accuracy","unit":"%","direction":"higher","protocol":"4K"},
    {"benchmark":"RULER-NIAH","metric":"Average accuracy","unit":"%","direction":"higher","protocol":"8K"},
    {"benchmark":"RULER-NIAH","metric":"Average accuracy","unit":"%","direction":"higher","protocol":"16K"},
    {"benchmark":"RULER-NIAH","metric":"Average accuracy","unit":"%","direction":"higher","protocol":"32K"},
    {"benchmark":"RULER-NIAH","metric":"Average accuracy","unit":"%","direction":"higher","protocol":"64K"},
    {"benchmark":"RULER-NIAH","metric":"Average accuracy","unit":"%","direction":"higher","protocol":"128K"},
    {"benchmark":"RULER-NIAH across lengths","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"BF16","effective_bits":"16.00"}, "100.00 99.75 99.31 98.44 96.97 87.22 96.95"),
    ({"method":"OSCAR","effective_bits":"3.78"}, "99.56 98.64 98.34 96.01 90.39 78.65 93.60"),
    ({"method":"RAQ-MLA","effective_bits":"2.66"}, "99.38 99.06 97.96 95.74 90.69 79.13 93.66"),
],
    model="GLM-4.7-Flash",
    notes="BPE is effective bits per cached element. Each length averages eight subtasks of 100 samples each.")

table(9, "Table 3", [
    {"benchmark":"AIME25","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GPQA-Diamond","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"RAQ-MLA step A","protocol":"Latent naive, positional key BF16","effective_bits":"3.78"}, "83.33 71.72"),
    ({"method":"RAQ-MLA step B","protocol":"Latent clip + tail, positional key BF16","effective_bits":"3.78"}, "86.67 76.26"),
    ({"method":"RAQ-MLA step C","protocol":"Latent Hadamard, positional key BF16","effective_bits":"3.78"}, "86.67 69.19"),
    ({"method":"RAQ-MLA step D","protocol":"Latent OSCAR, positional key BF16","effective_bits":"3.78"}, "87.78 72.06"),
    ({"method":"RAQ-MLA step E","protocol":"Latent value-aware, positional key BF16","effective_bits":"3.78"}, "92.22 76.09"),
    ({"method":"RAQ-MLA step F","protocol":"Latent value-aware, positional key direct","effective_bits":"2.47"}, "87.78 74.24"),
    ({"method":"RAQ-MLA step G","protocol":"Latent value-aware, positional key score-aware","effective_bits":"2.47"}, "92.22 75.25"),
],
    model="GLM-4.7-Flash",
    notes="BPE is effective bits per cached element.")

coverage("Tables 1–3 include absolute task scores, retrieval by length and all latent and positional key ablations. Mean changes, memory plot and latency comparison are excluded.")
