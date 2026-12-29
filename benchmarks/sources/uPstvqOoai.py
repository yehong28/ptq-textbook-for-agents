# ORQA: Fast and Memory-Efficient Hybrid Reasoning with a Quantized Reasoner
tasks = ["AIME 2024 and 2025", "GPQA-Diamond", "LiveCodeBench v5"]
cols = [dict(benchmark=b, metric=m, unit=u, direction=d) for b in tasks for m,u,d in
        [("accuracy", "%", "higher"), ("TPS", "tokens/s", "higher"), ("LLM ratio", "%", "lower")]]
table(6, "Table 1", cols, [
    (dict(method="Target only"), "78.3 18.8 100.0 59.6 19.2 100.0 64.3 19.5 100.0"),
    (dict(method="BERT", protocol="Query level"), "43.3 134.9 21.7 41.4 142.7 23.7 44.8 105.8 42.9"),
    (dict(method="LLM", protocol="Query level"), "70.0 47.6 81.7 37.4 164.5 10.1 38.6 125.4 29.5"),
    (dict(method="MF", protocol="Query level"), "41.7 144.9 15.0 38.4 136.5 27.8 38.1 135.6 22.4"),
    (dict(method="SW", protocol="Query level"), "48.3 128.7 25.0 42.4 135.4 26.3 42.4 114.7 35.2"),
    (dict(method="R-Stitch", protocol="Token level"), "66.7 46.0 23.7 54.6 36.2 33.5 56.2 34.3 34.1"),
    (dict(method="R2R", protocol="Token level"), "70.0 53.6 20.9 60.1 34.7 34.2 60.0 41.0 27.4"),
    (dict(method="ORQA", protocol="Token level, 2-bit reasoner"), "75.6 55.1 22.9 59.4 49.1 36.5 62.4 55.8 20.5"),
], model="Qwen3-32B", notes="The model field names the target LLM.")
table(6, "Table 1", cols, [
    (dict(method="Target only"), "66.7 38.5 100.0 57.4 39.8 100.0 54.5 38.6 100.0"),
    (dict(method="BERT", protocol="Query level"), "26.7 198.5 21.7 36.2 243.0 23.7 28.6 158.6 42.9"),
    (dict(method="LLM", protocol="Query level"), "58.3 75.0 81.7 32.7 276.9 9.1 20.7 185.7 29.0"),
    (dict(method="MF", protocol="Query level"), "21.1 210.7 15.0 35.4 233.2 27.8 22.9 197.5 21.9"),
    (dict(method="SW", protocol="Query level"), "33.3 179.2 26.7 34.8 196.2 27.8 27.6 159.4 36.2"),
    (dict(method="R-Stitch", protocol="Token level"), "46.7 72.6 24.2 39.9 75.4 28.2 37.1 77.1 22.4"),
    (dict(method="R2R", protocol="Token level"), "58.3 69.0 26.0 47.0 68.6 31.1 43.8 70.7 25.3"),
    (dict(method="ORQA", protocol="Token level, 2-bit reasoner"), "63.3 74.1 18.4 53.5 68.9 26.5 46.7 68.4 25.3"),
], model="Qwen3-8B", notes="The model field names the target LLM.")
table(7, "Table 2", [cols[i] for i in (0,2,3,5)] + [dict(benchmark="Ablation", metric="Memory overhead", unit="×", direction="lower")], [
    (dict(method="Baseline"), "13.3 18.2 36.9 25.4 1.000"),
    (dict(method="+ KV transplant"), "34.4 13.0 48.7 16.9 0.824"),
    (dict(method="+ Calibration recipes"), "58.9 11.4 50.3 17.3 0.824"),
    (dict(method="+ Quant-ifier"), "66.7 8.2 52.5 13.8 0.825"),
    (dict(method="+ Weight infusion (ORQA)"), "66.7 8.2 52.5 13.8 0.668"),
], model="Qwen3-8B", protocol="Cumulative ORQA ablation")
table(8, "Table 3", [dict(model="Qwen3-32B"), dict(model="Qwen3-8B")], [
    (dict(method="Target Only"), "74.02 22.60"),
    (dict(method="R-Stitch"), "84.95 31.03"),
    (dict(method="R2R"), "86.24 31.77"),
    (dict(method="Naive Hybrid"), "96.24 34.28"),
    (dict(method="ORQA"), "71.60 21.50"),
], benchmark="Reasoning strategies", metric="Total peak GPU memory", unit="GB", direction="lower")
coverage("Tables 1 and 2 and total memory from Table 3. Excludes component breakdown and plotted trade-offs.")
