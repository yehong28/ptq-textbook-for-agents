# BitNest: Bit-Nested Speculative Decoding for Memory-Efficient LLM Inference Acceleration
tasks = ["WikiText-2","GSM8K","Code","ShareGPT","LongDoc","PG19"]
table(6, "Table 1", [dict(benchmark=b) for b in tasks], [
    (dict(method="QSpec", model="LLaMA-2-7B", protocol="W4A4 → W4A16"), "1.35 1.43 1.46 1.46 1.44 1.40"),
    (dict(method="QuantSpec", model="LLaMA-2-7B", protocol="W4A16 → W16A16"), "1.17 1.19 1.23 1.22 1.17 1.12"),
    (dict(method="Draft & Verify", model="LLaMA-2-7B", protocol="W16A16 → W16A16"), "0.96 1.14 1.16 1.20 1.16 1.01"),
    (dict(method="BitNest", model="LLaMA-2-7B", protocol="W4A8 → W8A8"), "1.50 1.59 1.59 1.61 1.60 1.57"),
    (dict(method="QSpec", model="LLaMA-3-8B", protocol="W4A4 → W4A16"), "1.38 1.56 1.55 1.52 1.51 1.41"),
    (dict(method="QuantSpec", model="LLaMA-3-8B", protocol="W4A16 → W16A16"), "1.13 1.21 1.18 1.30 1.07 1.13"),
    (dict(method="Draft & Verify", model="LLaMA-3-8B", protocol="W16A16 → W16A16"), "1.01 1.14 1.15 1.21 1.10 1.10"),
    (dict(method="BitNest", model="LLaMA-3-8B", protocol="W4A8 → W8A8"), "1.53 1.55 1.59 1.59 1.56 1.49"),
    (dict(method="BitNest", model="Qwen2-7B", protocol="W4A8 → W8A8"), "1.48 1.53 1.54 1.55 1.53 1.52"),
    (dict(method="BitNest", model="Qwen2.5-7B", protocol="W4A8 → W8A8"), "1.52 1.58 1.57 1.58 1.59 1.57"),
], metric="Decoding speedup",unit="×",direction="higher",notes="Versus 16-bit autoregressive baseline in the same engine.")
table(7, "Table 2", [dict(benchmark=b, metric="accuracy" if i==1 else "perplexity",
        direction="higher" if i==1 else "lower") for i,b in enumerate(tasks)], [
    (dict(method="FP16", model="LLaMA-2-7B"), "5.4706 13.6 2.6069 2.2206 4.3336 9.6594"),
    (dict(method="W8A8", model="LLaMA-2-7B"), "5.4762 13.4 2.6101 2.2229 4.3374 9.6686"),
    (dict(method="QSpec (W4A16)", model="LLaMA-2-7B"), "5.650 12.5 2.642 2.389 4.640 10.052"),
    (dict(method="BitNest", model="LLaMA-2-7B", protocol="W4A8 draft, W8A8 target"), "5.5123 13.8 2.6123 2.2321 4.3540 9.7616"),
    (dict(method="FP16", model="LLaMA-3-8B"), "6.1389 50.1 2.7131 2.6462 5.2592 11.8364"),
    (dict(method="W8A8", model="LLaMA-3-8B"), "6.1617 50.0 2.7192 2.6551 5.2755 11.8722"),
    (dict(method="QSpec (W4A16)", model="LLaMA-3-8B"), "6.383 37.0 2.680 2.407 5.595 12.366"),
    (dict(method="BitNest", model="LLaMA-3-8B", protocol="W4A8 draft, W8A8 target"), "6.2256 49.8 2.7327 2.6639 5.3117 11.9476"),
    (dict(method="FP16", model="Qwen2-7B"), "7.1337 79.4 2.2112 2.3278 5.2482 13.7653"),
    (dict(method="W8A8", model="Qwen2-7B"), "7.1519 78.9 2.2131 2.3319 5.2582 13.8070"),
    (dict(method="BitNest", model="Qwen2-7B", protocol="W4A8 draft, W8A8 target"), "7.1759 77.6 2.2274 2.3397 5.2781 13.8628"),
    (dict(method="FP16", model="Qwen2.5-7B"), "6.8507 82.9 2.0979 2.3959 5.5095 12.8805"),
    (dict(method="W8A8", model="Qwen2.5-7B"), "6.8723 83.2 2.1011 2.4003 5.5193 12.9236"),
    (dict(method="BitNest", model="Qwen2.5-7B", protocol="W4A8 draft, W8A8 target"), "6.9062 82.0 2.1124 2.4061 5.5384 12.9981"),
])
table(8, "Table 4", [dict(metric="throughput",unit="tok/s"),dict(metric="speedup",unit="×"),
        dict(metric="energy",unit="J/token",direction="lower")], [
    (dict(method="FP16 AR", model="LLaMA-2-7B-32K", hardware="NVIDIA Jetson Orin NX16"), "6.0 1.00 1.52"),
    (dict(method="W8A8 AR", model="LLaMA-2-7B-32K", hardware="NVIDIA Jetson Orin NX16"), "7.8 ∼1.30 1.15"),
    (dict(method="BitNest", model="LLaMA-2-7B-32K", hardware="NVIDIA Jetson Orin NX16"), "9.0–9.3 ∼1.50 0.95"),
    (dict(method="FP16 AR", model="Llama-3.2-3B", hardware="NVIDIA Jetson Orin NX8"), "10.6 1.00 0.768"),
    (dict(method="W8A8 AR", model="Llama-3.2-3B", hardware="NVIDIA Jetson Orin NX8"), "14.0 1.32 0.54"),
    (dict(method="BitNest", model="Llama-3.2-3B", hardware="NVIDIA Jetson Orin NX8"), "15.5–16.6 1.46–1.57 0.46"),
], benchmark="Edge decoding",direction="higher")
coverage("Tables 1, 2 and 4, including ranges. Omits unsupported Qwen entries, memory and precision analysis.")
