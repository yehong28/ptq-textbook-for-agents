# Q166  ForesightKV: Optimizing KV Cache Eviction for Reasoning Models by Learning Long-Term Contribution

table(8, "Table 6", [
    {"benchmark":"GPQA"},
    {"benchmark":"LiveCodeBench"},
], [
    ({"method":"Full"}, "54.6 63.4"),
],
    model="Qwen3-4B",
    metric="Score",
    direction="higher")

table(8, "Table 6", [
    {"benchmark":"GPQA","protocol":"1K"},
    {"benchmark":"GPQA","protocol":"2K"},
    {"benchmark":"GPQA","protocol":"4K"},
    {"benchmark":"LiveCodeBench","protocol":"1K"},
    {"benchmark":"LiveCodeBench","protocol":"2K"},
], [
    ({"method":"H2O"}, "25.2 29.7 43.1 28.3 42.5"),
    ({"method":"SnapKV"}, "16.9 34.8 49.1 27.0 48.1"),
    ({"method":"R-KV"}, "23.0 40.0 50.7 34.4 52.0"),
    ({"method":"ForesightKV(w/o RL)"}, "44.2 51.2 52.4 55.7 61.5"),
    ({"method":"ForesightKV"}, "45.2 51.3 53.7 55.7 61.1"),
],
    model="Qwen3-4B",
    metric="Score",
    direction="higher")

table(8, "Table 7", [
    {"method":"Full Model"},
    {"method":"R-KV"},
    {"method":"SnapKV"},
    {"method":"H2O"},
    {"method":"ForesightKV"},
], [
    ({"benchmark":"LongBench Single-document QA"}, "41.88 37.39 37.29 35.26 41.07"),
    ({"benchmark":"LongBench Multi-document QA"}, "43.97 42.45 42.56 40.51 43.46"),
    ({"benchmark":"LongBench Summarization"}, "27.48 24.08 24.97 21.13 27.39"),
    ({"benchmark":"LongBench Few-shot Learning"}, "62.73 59.39 60.71 59.27 60.48"),
    ({"benchmark":"LongBench Synthetic Tasks"}, "48.88 50.02 50.02 48.50 49.55"),
    ({"benchmark":"LongBench Code Completion"}, "2.29 1.91 1.64 3.17 3.41"),
    ({"benchmark":"LongBench Overall Average"}, "39.41 37.11 37.50 35.74 38.95"),
],
    model="Qwen3-4B",
    metric="Score",
    direction="higher",
    protocol="1K budget, non-thinking mode, one compression after prefill")

coverage("Tables 6–7 cover the generalization and LongBench scores. Reward and sampling ablations, efficiency and loss ratios are omitted.")
