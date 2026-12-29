# CQDc2CcjFm  Under review as a conference paper at ICLR 2027

table(8, "Table 2", [
    {"method":"BF16"},
    {"method":"HQQ","kv_bits":"2"},
    {"method":"KIVI","kv_bits":"2"},
    {"method":"TQ-2.5","kv_bits":"2.5"},
    {"method":"µ-Z","kv_bits":"2"},
    {"method":"TQ","kv_bits":"3"},
    {"method":"µ-Z","kv_bits":"3"},
    {"method":"HQQ","kv_bits":"4"},
    {"method":"KIVI","kv_bits":"4"},
    {"method":"KVT ∗","kv_bits":"4"},
    {"method":"TQ","kv_bits":"4"},
    {"method":"µ-Z","kv_bits":"4"},
    {"method":"HQQ","kv_bits":"8"},
    {"method":"µ-Z","kv_bits":"8"},
], [
    ({"model":"Qwen3-0.6B"}, "24.20 8.93 18.88 8.99 20.73 10.21 23.65 16.51 23.67 23.84 10.94 24.11 24.20 24.20"),
    ({"model":"Llama-3.2-3B"}, "29.20 14.38 27.36 26.40 27.50 28.70 29.13 28.85 28.98 28.84 28.80 29.08 29.17 29.22"),
    ({"model":"Llama-3.1-8B-Inst."}, "39.21 23.54 37.57 36.66 38.62 38.49 38.94 39.08 39.13 39.07 38.79 39.19 39.06 39.25"),
    ({"model":"Qwen3-8B"}, "37.70 19.22 35.62 33.85 36.04 36.70 37.00 37.33 37.61 37.05 37.14 37.75 37.69 37.73"),
],
    benchmark="LongBench-v1",
    metric="Average score",
    direction="higher",
    protocol="21 tasks",
    notes="KVTuner is a nominal 4-bit allocation. TQ-2.5 denotes K3V2.")

coverage("Table 2 includes the complete LongBench model rows. The interleaved Table 1 task header and per-category appendix are excluded.")
