# 6PlfDcC0PM  Under review as a conference paper at ICLR 2027

table(6, "Table 1", [
    {"benchmark":"ARC-c","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"WG","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"TQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"OpenLLM Leaderboard v1","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"Kimi-K2.5","method":"Reference"}, "74.06 94.39 89.53 81.93 91.96 62.69 82.43"),
    ({"model":"Kimi-K2.5","method":"Dense NVFP4"}, "73.21 93.35 89.23 81.45 91.87 62.29 81.90"),
    ({"model":"Kimi-K2.5","method":"JSQ","format":"Paired 4:8 NVFP4 W4A4 experts"}, "59.22 68.92 71.87 73.88 80.95 50.58 67.57"),
    ({"model":"Kimi-K2.5","method":"SGPTQ","format":"Paired 4:8 NVFP4 W4A4 experts"}, "63.05 79.30 82.10 79.72 84.39 54.92 73.91"),
    ({"model":"Kimi-K2.5","method":"OBR","format":"Paired 4:8 NVFP4 W4A4 experts"}, "63.65 82.79 82.49 80.35 85.34 55.78 75.07"),
    ({"model":"Kimi-K2.5","method":"Ours","format":"Paired 4:8 NVFP4 W4A4 experts"}, "69.97 88.70 85.34 82.40 88.57 60.28 79.21"),
    ({"model":"Qwen3.5-397B-A17B","method":"Reference"}, "79.10 85.06 89.49 76.16 90.85 60.97 80.27"),
    ({"model":"Qwen3.5-397B-A17B","method":"Dense NVFP4"}, "79.15 78.85 89.49 75.95 90.75 59.59 78.96"),
    ({"model":"Qwen3.5-397B-A17B","method":"JSQ","format":"Paired 4:8 NVFP4 W4A4 experts"}, "75.51 4.62 84.29 78.06 82.43 52.80 62.95"),
    ({"model":"Qwen3.5-397B-A17B","method":"SGPTQ","format":"Paired 4:8 NVFP4 W4A4 experts"}, "74.74 49.81 85.67 78.77 81.02 55.15 70.86"),
    ({"model":"Qwen3.5-397B-A17B","method":"OBR","format":"Paired 4:8 NVFP4 W4A4 experts"}, "75.00 65.28 86.00 78.85 81.89 55.30 73.72"),
    ({"model":"Qwen3.5-397B-A17B","method":"Ours","format":"Paired 4:8 NVFP4 W4A4 experts"}, "74.49 71.65 86.97 78.30 84.74 55.10 75.21"),
    ({"model":"Qwen3-30B-A3B","method":"Reference"}, "69.45 89.54 79.34 69.61 77.92 53.78 73.27"),
    ({"model":"Qwen3-30B-A3B","method":"Dense NVFP4"}, "67.80 88.32 78.04 70.38 77.15 52.52 72.37"),
    ({"model":"Qwen3-30B-A3B","method":"JSQ","format":"Paired 4:8 NVFP4 W4A4 experts"}, "52.13 65.88 60.70 62.19 51.68 43.14 55.96"),
    ({"model":"Qwen3-30B-A3B","method":"SGPTQ","format":"Paired 4:8 NVFP4 W4A4 experts"}, "56.14 72.86 66.51 65.98 56.33 48.72 61.09"),
    ({"model":"Qwen3-30B-A3B","method":"OBR","format":"Paired 4:8 NVFP4 W4A4 experts"}, "56.23 72.40 66.60 65.04 57.50 48.76 61.09"),
    ({"model":"Qwen3-30B-A3B","method":"Ours","format":"Paired 4:8 NVFP4 W4A4 experts"}, "59.73 79.45 69.89 67.80 63.60 52.15 65.44"),
],
    benchmark_version="OpenLLM Leaderboard v1")

table(7, "Table 2", [
    {"benchmark":"AIME25","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GPQA Diamond","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MATH500","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Three reasoning tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Reference"}, "95.67 89.49 96.36 93.84"),
    ({"method":"JSQ","format":"Paired 4:8 NVFP4 W4A4"}, "7.33 13.43 27.76 16.17"),
    ({"method":"SGPTQ","format":"Paired 4:8 NVFP4 W4A4"}, "68.33 68.48 94.24 77.02"),
    ({"method":"OBR","format":"Paired 4:8 NVFP4 W4A4"}, "74.67 71.62 94.64 80.31"),
    ({"method":"Ours","format":"Paired 4:8 NVFP4 W4A4"}, "84.67 76.46 96.28 85.80"),
],
    model="Kimi-K2.5")

coverage("Tables 1 and 2 include the absolute accuracy values and averages. Recovery percentages, truncation rates and alternatives in Table 3 are omitted.")
