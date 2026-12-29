# Q200  Semantic Integrity Matters: Benchmarking and Preserving High-Density Reasoning in KV Cache Compression

table(9, "Table 3", [
    {"method":"FullKV"},
], [
    ({}, "45.55"),
],
    model="LLaMA-3-8B-Instruct",
    benchmark="HotpotQA",
    metric="Score",
    direction="higher")

table(9, "Table 3", [
    {"method":"StreamingLLM"},
    {"method":"H2O"},
    {"method":"SnapKV"},
    {"method":"PyramidKV"},
    {"method":"ChunkKV"},
    {"method":"ShotKV"},
], [
    ({"protocol":"10% compression"}, "40.27 40.84 43.36 43.80 43.27 43.60"),
    ({"protocol":"30% compression"}, "42.18 42.75 44.12 44.56 44.05 44.38"),
],
    model="LLaMA-3-8B-Instruct",
    benchmark="HotpotQA",
    metric="Score",
    direction="higher")

coverage("Table 3 includes HotpotQA across compression ratios and the shared FullKV score. In-context, arithmetic and timing comparisons are excluded.")
