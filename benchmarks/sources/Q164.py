# Q164  ManifoldKV: Training-Free KV Cache Compression via Euclidean Outlier Detection

table(7, "Table 4", [
    {"benchmark":"RULER","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"ManifoldKV (Ours)","protocol":"With AdaKV, Comp. 0.20"}, "95.73"),
    ({"method":"KeyDiff","protocol":"With AdaKV, Comp. 0.20"}, "95.66"),
    ({"method":"SnapKV","protocol":"With AdaKV, Comp. 0.20"}, "89.33"),
    ({"method":"DuoAttention*","protocol":"Architectural/calibrated, Comp. 0.20"}, "95.36"),
    ({"method":"KeyDiff","protocol":"Standalone, Comp. 0.20"}, "92.93"),
    ({"method":"SnapKV","protocol":"Standalone, Comp. 0.20"}, "83.97"),
    ({"method":"CriticalKV (Value-aware)","protocol":"Standalone, Comp. 0.20"}, "78.90"),
    ({"method":"StreamingLLM","protocol":"Standalone, Comp. 0.20"}, "59.30"),
    ({"method":"Windowed-4K (Ours)","protocol":"64K windowed, Comp. 0.25"}, "84.29"),
    ({"method":"Windowed-8K (Ours)","protocol":"64K windowed, Comp. 0.25"}, "83.92"),
    ({"method":"KeyDiff","protocol":"64K windowed, Comp. 0.25"}, "81.09"),
    ({"method":"Global ManifoldKV","protocol":"64K windowed, Comp. 0.25"}, "35.2"),
],
    model="Llama-3.1-8B")

table(8, "Table 8", [
    {"method":"ManifoldKV"},
    {"method":"KeyDiff"},
], [
    ({"benchmark":"LongBench QA (avg)"}, "43.13 37.84"),
    ({"benchmark":"LongBench Summarization (avg)"}, "25.25 24.88"),
    ({"benchmark":"LongBench Few-shot (avg)"}, "67.87 65.15"),
    ({"benchmark":"LongBench Overall"}, "45.42 42.62"),
],
    model="Qwen3-8B",
    metric="Score",
    direction="higher",
    protocol="20% compression")

coverage("RULER Table 4 and LongBench Table 8 include all rows. Additional window, compression, model-transfer and recall tables are excluded.")
