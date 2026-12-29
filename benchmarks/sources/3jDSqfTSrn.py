# 3jDSqfTSrn  Published as a conference paper at ICLR 2026

table(9, "Table 1", [
    {"benchmark":"Wiki","metric":"Perplexity","direction":"lower"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Winogrande","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"granite-3.3-8b","method":"BF16"}, "4.72 80.41 61.49 72.38 62.47 60.55"),
    ({"model":"granite-3.3-8b","method":"UE4M3","format":"FP4 microscaling","group_size":"8"}, "7.43 76.50 55.98 67.88 32.37 48.82"),
    ({"model":"granite-3.3-8b","method":"UE4M3-S","format":"FP4 microscaling","group_size":"8"}, "5.39 78.84 58.86 71.27 44.88 55.23"),
    ({"model":"granite-3.3-8b","method":"UE5M3 (ours)","format":"FP4 microscaling","group_size":"8"}, "5.04 79.98 60.26 73.01 56.17 57.51"),
    ({"model":"llama-3.1-8b","method":"BF16"}, "6.24 79.87 60.05 73.48 50.49 63.28"),
    ({"model":"llama-3.1-8b","method":"UE4M3","format":"FP4 microscaling","group_size":"8"}, "7.23 78.29 57.72 72.06 32.30 56.18"),
    ({"model":"llama-3.1-8b","method":"UE4M3-S","format":"FP4 microscaling","group_size":"8"}, "6.76 78.84 58.71 72.61 43.21 60.99"),
    ({"model":"llama-3.1-8b","method":"UE5M3 (ours)","format":"FP4 microscaling","group_size":"8"}, "6.79 78.84 58.94 72.14 42.15 60.97"),
    ({"model":"nemotron-nano-9b-v2","method":"BF16"}, "8.08 80.30 58.22 73.24 79.61 73.86"),
    ({"model":"nemotron-nano-9b-v2","method":"UE4M3","format":"FP4 microscaling","group_size":"8"}, "8.92 79.32 57.57 70.56 72.71 71.12"),
    ({"model":"nemotron-nano-9b-v2","method":"UE4M3-S","format":"FP4 microscaling","group_size":"8"}, "8.42 79.54 57.62 72.53 78.92 72.03"),
    ({"model":"nemotron-nano-9b-v2","method":"UE5M3 (ours)","format":"FP4 microscaling","group_size":"8"}, "8.39 80.03 57.57 71.19 77.71 72.29"),
    ({"model":"bamba-9b-v2","method":"BF16"}, "6.21 80.96 62.18 73.95 42.15 64.96"),
    ({"model":"bamba-9b-v2","method":"UE4M3","format":"FP4 microscaling","group_size":"8"}, "21.25 76.44 45.90 57.85 2.65 36.36"),
    ({"model":"bamba-9b-v2","method":"UE4M3-S","format":"FP4 microscaling","group_size":"8"}, "6.53 80.41 61.64 71.90 40.41 63.80"),
    ({"model":"bamba-9b-v2","method":"UE5M3 (ours)","format":"FP4 microscaling","group_size":"8"}, "6.53 80.52 61.51 72.61 39.42 64.11"),
])

coverage("Table 1 includes the BF16 reference and all scale formats at block size 8. UE4M3-S includes per-tensor scaling. Perplexity curves and supplementary experiments are excluded.")
