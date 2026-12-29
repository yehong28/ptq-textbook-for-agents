# Q194  RaBitQCache: Rotated Binary Quantization for KVCache in Long Context LLM Inference

table(6, "Table 2", [
    {"model":"Longchat-7B-v1.5-32k","metric":"Generation score","direction":"higher"},
    {"model":"Longchat-7B-v1.5-32k","metric":"Attention recall","direction":"higher","unit":"%"},
    {"model":"LLaMA-3.1-8B","metric":"Generation score","direction":"higher"},
    {"model":"LLaMA-3.1-8B","metric":"Attention recall","direction":"higher","unit":"%"},
], [
    ({"method":"Full","protocol":"Budget -(100%)"}, "35.78 100 50.58 100"),
    ({"method":"Oracle","protocol":"Budget 1024 (11.4%)"}, "35.84 89.3 50.31 86.9"),
    ({"method":"RaBitQ","protocol":"Budget p = 0.95 (17.33%)"}, "36.21 89.8 50.6 90.7"),
    ({"method":"Quest","protocol":"Budget 256 (2.84%)"}, "30.50 27.3 36.71 53.3"),
    ({"method":"Quest","protocol":"Budget 1024 (11.38%)"}, "35.30 58.1 46.52 82.6"),
    ({"method":"Quest","protocol":"Budget 4096 (40.29%)"}, "36.28 86.1 49.24 92.9"),
    ({"method":"Quest","protocol":"Budget 8192 (64.57%)"}, "36.11 94.7 50.43 97.0"),
    ({"method":"DS","protocol":"Budget 256 (2.86%)"}, "3.75 10.0 49.06 42.7"),
    ({"method":"DS","protocol":"Budget 1024 (11.42%)"}, "9.52 20.4 50.28 68.4"),
    ({"method":"DS","protocol":"Budget 4096 (40.33%)"}, "21.28 47.8 50.40 90.7"),
    ({"method":"DS","protocol":"Budget 8192 (64.60%)"}, "32.58 67.4 50.47 96.9"),
    ({"method":"SparQ","protocol":"Budget Ratio=0.25 (25.00%)"}, "35.91 93.1 50.15 89.8"),
],
    benchmark="LongBench",
    notes="Average over 13 datasets.")

coverage("Table 2 includes paired generation and attention recall results at each budget. Other scales, sensitivity checks and operator timing results are excluded.")
