# Q215  ParisKV: Fast and Drift-Robust KV-Cache Retrieval for Long-Context LLMs

table(7, "Table 2", [
    {"benchmark":"GPQA diamond","metric":"pass@1","unit":"%","direction":"higher"},
    {"benchmark":"MATH500","metric":"pass@1","unit":"%","direction":"higher"},
    {"benchmark":"AIME 2025","metric":"pass@8","unit":"%","direction":"higher"},
], [
    ({"model":"Qwen-3-4B","method":"Model reference"}, "64.14 88.60 86.67"),
    ({"model":"Qwen-3-4B","method":"PQCache"}, "38.38 58.80 3.33"),
    ({"model":"Qwen-3-4B","method":"MagicPIG"}, "32.32 46.40 6.67"),
    ({"model":"Qwen-3-4B","method":"ParisKV (Ours)"}, "72.22 92.80 80.00"),
    ({"model":"DS-R1-Llam-8B","method":"Model reference"}, "49.49 80.40 50.00"),
    ({"model":"DS-R1-Llam-8B","method":"PQCache"}, "23.81 66.75 13.30"),
    ({"model":"DS-R1-Llam-8B","method":"MagicPIG"}, "27.78 49.00 13.30"),
    ({"model":"DS-R1-Llam-8B","method":"ParisKV (Ours)"}, "57.07 84.40 53.30"),
    ({"model":"Qwen-3-8B","method":"Model reference"}, "54.54 87.40 83.33"),
    ({"model":"Qwen-3-8B","method":"PQCache"}, "47.85 69.21 16.67"),
    ({"model":"Qwen-3-8B","method":"MagicPIG"}, "33.84 45.80 10.00"),
    ({"model":"Qwen-3-8B","method":"ParisKV (Ours)"}, "55.05 93.00 73.33"),
],
    notes="Pass settings follow the column headers.")

table(8, "Table 3", [
    {"split":"Overall"},
    {"split":"Short Easy"},
    {"split":"Short Hard"},
    {"split":"Medium Easy"},
    {"split":"Medium Hard"},
    {"split":"Long Easy"},
    {"split":"Long Hard"},
], [
    ({"model":"Qwen3-4B","method":"Model reference"}, "25.84 27.12 16.53 36.36 25.20 26.67 28.57"),
    ({"model":"Qwen3-4B","method":"PQCache"}, "17.91 16.95 19.00 13.60 19.00 20.00 19.05"),
    ({"model":"Qwen3-4B","method":"MagicPIG"}, "16.70 18.64 10.74 14.77 20.47 28.89 12.70"),
    ({"model":"Qwen3-4B","method":"ParisKV (Ours)"}, "24.60 35.59 19.49 26.14 22.05 28.89 23.81"),
    ({"model":"Qwen-3-8B","method":"Model reference"}, "33.59 50.85 34.71 32.95 25.98 37.78 28.57"),
    ({"model":"Qwen-3-8B","method":"PQCache"}, "25.50 23.70 31.60 28.20 24.00 25.00 20.00"),
    ({"model":"Qwen-3-8B","method":"MagicPIG"}, "10.34 8.47 15.70 7.95 7.87 13.33 7.94"),
    ({"model":"Qwen-3-8B","method":"ParisKV (Ours)"}, "33.07 52.54 34.71 34.09 26.77 37.21 19.67"),
    ({"model":"DS-R1-Llam-8B","method":"Model reference"}, "13.12 18.64 15.70 12.50 8.66 11.11 14.29"),
    ({"model":"DS-R1-Llam-8B","method":"PQCache"}, "19.90 18.60 21.50 21.60 22.20 15.60 14.30"),
    ({"model":"DS-R1-Llam-8B","method":"MagicPIG"}, "13.92 15.25 11.57 11.36 14.17 17.78 17.46"),
    ({"model":"DS-R1-Llam-8B","method":"ParisKV (Ours)"}, "28.43 37.29 25.62 28.41 25.20 31.11 30.16"),
],
    benchmark="LongBench",
    metric="Accuracy",
    unit="%",
    direction="higher",
    benchmark_version="V2")

coverage("Tables 2–3 include all reported retrieval methods and model references. Table 2 follows its individual pass@k headers. Throughput and appendix comparisons are excluded.")
