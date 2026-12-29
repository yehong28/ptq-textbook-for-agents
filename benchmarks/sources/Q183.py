# Q183  LRAgent: Efficient KV Cache Sharing for Multi-LoRA LLM Agents

table(7, "Table 3", [
    {"benchmark":"HotpotQA","metric":"Accuracy","unit":"%","direction":"higher","split":"Easy"},
    {"benchmark":"HotpotQA","metric":"Accuracy","unit":"%","direction":"higher","split":"Medium"},
    {"benchmark":"HotpotQA","metric":"Accuracy","unit":"%","direction":"higher","split":"Hard"},
    {"benchmark":"HotpotQA","metric":"Accuracy","unit":"%","direction":"higher","split":"Avg."},
    {"benchmark":"ScienceQA","metric":"Accuracy","unit":"%","direction":"higher","split":"1-4"},
    {"benchmark":"ScienceQA","metric":"Accuracy","unit":"%","direction":"higher","split":"5-8"},
    {"benchmark":"ScienceQA","metric":"Accuracy","unit":"%","direction":"higher","split":"9-12"},
    {"benchmark":"ScienceQA","metric":"Accuracy","unit":"%","direction":"higher","split":"Avg."},
], [
    ({"method":"Non-Shared"}, "42.80 41.95 31.90 38.88 70.63 60.54 76.75 69.31"),
    ({"method":"FullShared"}, "41.15 39.15 28.90 36.40 68.00 55.67 72.00 65.22"),
    ({"method":"DroidSpeak"}, "40.60 39.55 30.15 36.77 68.79 59.25 74.42 67.49"),
    ({"method":"BaseShared"}, "42.70 41.95 31.15 38.60 70.38 60.75 76.58 69.24"),
    ({"method":"BaseLRShared"}, "42.40 40.80 30.55 37.92 70.42 60.25 76.71 69.13"),
],
    model="LLaMA-3.1-8B-Instruct")

table(7, "Table 3", [
    {"benchmark":"HotpotQA","metric":"Accuracy","unit":"%","direction":"higher","split":"Easy"},
    {"benchmark":"HotpotQA","metric":"Accuracy","unit":"%","direction":"higher","split":"Medium"},
    {"benchmark":"HotpotQA","metric":"Accuracy","unit":"%","direction":"higher","split":"Hard"},
    {"benchmark":"HotpotQA","metric":"Accuracy","unit":"%","direction":"higher","split":"Avg."},
    {"benchmark":"ScienceQA","metric":"Accuracy","unit":"%","direction":"higher","split":"1-4"},
    {"benchmark":"ScienceQA","metric":"Accuracy","unit":"%","direction":"higher","split":"5-8"},
    {"benchmark":"ScienceQA","metric":"Accuracy","unit":"%","direction":"higher","split":"9-12"},
    {"benchmark":"ScienceQA","metric":"Accuracy","unit":"%","direction":"higher","split":"Avg."},
], [
    ({"method":"Non-Shared"}, "41.30 37.75 28.75 35.93 71.50 63.83 70.92 68.75"),
    ({"method":"FullShared"}, "39.60 33.95 24.80 32.78 68.83 57.33 64.25 63.47"),
    ({"method":"DroidSpeak"}, "40.85 35.65 26.95 34.48 68.88 59.54 69.96 66.13"),
    ({"method":"BaseShared"}, "40.95 37.60 29.00 35.85 70.75 63.25 70.25 68.08"),
    ({"method":"BaseLRShared"}, "41.10 37.70 27.15 35.32 69.71 62.08 70.17 67.32"),
],
    model="Ministral-8B-Instruct")

coverage("Table 3 includes accuracy and averages. Relative changes, similarity diagnostics and resource tables are excluded.")
