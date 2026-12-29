# Q403  Inference-Time Hyper-Scaling with KV Cache Compression

table(8, "Table 1", [
    {"method":"Vanilla","protocol":"CR 1×"},
    {"protocol":"CR 2×","method":"H2O"},
    {"protocol":"CR 2×","method":"TOVA"},
    {"protocol":"CR 2×","method":"Quest"},
    {"protocol":"CR 2×","method":"DMC"},
    {"protocol":"CR 2×","method":"DMS"},
    {"protocol":"CR 3×","method":"H2O"},
    {"protocol":"CR 3×","method":"TOVA"},
    {"protocol":"CR 3×","method":"Quest"},
    {"protocol":"CR 3×","method":"DMC"},
    {"protocol":"CR 3×","method":"DMS"},
    {"protocol":"CR 4×","method":"H2O"},
    {"protocol":"CR 4×","method":"TOVA"},
    {"protocol":"CR 4×","method":"Quest"},
    {"protocol":"CR 4×","method":"DMC"},
    {"protocol":"CR 4×","method":"DMS"},
], [
    ({"benchmark":"GSM8K"}, "47.0 44.0 45.0 45.1 31.9 46.9 32.9 40.1 44.7 6.4 46.5 14.7 20.2 39.9 3.6 42.3"),
    ({"benchmark":"MMLU"}, "47.9 45.7 43.4 47.9 34.9 48.0 37.6 38.1 47.9 26.3 45.2 32.7 35.2 47.9 25.6 40.3"),
    ({"benchmark":"HellaSwag"}, "43.4 42.9 42.8 43.4 42.2 43.3 42.1 42.5 43.4 40.0 43.3 41.3 41.8 43.4 39.4 43.4"),
    ({"benchmark":"NIAH"}, "96.4 34.0 65.2 95.8 0.0 97.8 17.2 40.2 95.6 1.8 93.6 13.4 28.0 95.8 0.0 96.8"),
    ({"benchmark":"VT"}, "55.8 27.4 56.2 53.0 0.0 63.2 17.6 45.2 50.4 0.2 69.2 12.6 33.8 49.6 4.0 67.6"),
],
    model="Llama 3.2 1B Instruct",
    metric="Reported task score",
    direction="higher",
    notes="DMS was trained with a 16-token sliding window. Full-dense prefill makes Quest equivalent to Vanilla for MMLU and HellaSwag.")

table(8, "Table 2", [
    {"method":"Vanilla"},
    {"method":"DMS 8× (win=512)"},
], [
    ({"benchmark":"GPQA Diamond"}, "58.8 57.6"),
    ({"benchmark":"MMLU-Pro"}, "74.2 73.5"),
    ({"benchmark":"AIME 2024"}, "75.0 73.0"),
    ({"benchmark":"MATH-500"}, "95.1 95.5"),
    ({"benchmark":"HumanEval"}, "87.8 89.6"),
    ({"benchmark":"IFEval"}, "90.3 88.8"),
    ({"benchmark":"ArenaHard v0.1"}, "88.4 89.7"),
],
    model="Qwen3-8B",
    prompt="Think ✓",
    metric="Reported task score",
    direction="higher")

coverage("Tables 1 and 2 cover the two general-purpose comparisons at the printed cache compression ratios. The latency and inference-time scaling figures and appendix repeats with uncertainty are excluded.")
