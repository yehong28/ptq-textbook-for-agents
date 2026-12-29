# 2609.07664  Accuracy is Not Enough: A Divergence-Based

table(6, "Table III", [
    {"metric":"VRAM","direction":"lower","unit":"GB"},
    {"benchmark":"PIQA","metric":"Accuracy","direction":"higher","unit":"%"},
    {"benchmark":"PIQA","metric":"Flips from BF16","direction":"lower","unit":"%"},
    {"benchmark":"PIQA","metric":"TVD","direction":"lower"},
    {"benchmark":"MMLU","metric":"Accuracy","direction":"higher","unit":"%"},
    {"benchmark":"MMLU","metric":"Flips from BF16","direction":"lower","unit":"%"},
    {"benchmark":"MMLU","metric":"TVD","direction":"lower"},
], [
    ({"model":"Teuken-7B-base-v0.6","method":"BF16"}, "14.8 68.9 — — 31.1 — —"),
    ({"model":"Teuken-7B-base-v0.6","method":"Q4_K (Mixed)"}, "6.6 69.2 3.43 0.136 30.3 3.92 0.143"),
    ({"model":"Teuken-7B-base-v0.6","method":"Q4_0 (Uniform)"}, "6.1 68.7 4.84 0.560 30.3 4.58 0.541"),
    ({"model":"LLaMA-3.1-8B","method":"BF16"}, "14.8 77.3 — — 32.1 — —"),
    ({"model":"LLaMA-3.1-8B","method":"Q4_K (Mixed)"}, "5.7 77.1 2.72 0.052 32.2 2.48 0.055"),
    ({"model":"LLaMA-3.1-8B","method":"Q4_0 (Uniform)"}, "5.5 77.2 4.08 0.215 32.1 2.94 0.221"),
    ({"model":"Mistral-7B-v0.1","method":"BF16"}, "14.0 78.8 — — 33.5 — —"),
    ({"model":"Mistral-7B-v0.1","method":"Q4_K (Mixed)"}, "4.9 77.6 3.26 0.009 32.8 3.46 0.015"),
    ({"model":"Mistral-7B-v0.1","method":"Q4_0 (Uniform)"}, "4.6 76.9 4.08 0.030 31.9 6.08 0.030"),
],
    benchmark="Model inference",
    shots="0")

coverage("Table III includes the BF16 and mixed and uniform four-bit comparisons across reasoning and knowledge tasks. Plotted sweeps and the complete tables following references are excluded.")
