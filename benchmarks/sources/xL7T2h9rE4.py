# BellowsKV: One Latent Cache for Many Layers, Expanded on Demand
table(8, "Table 2", [dict(model=m, protocol=t) for m in ["Qwen3-32B","Qwen3-30B-A3B"]
        for t in ["Protocol C, ∼8× tier","Protocol C, ∼16× tier"]], [
    (dict(method="Dense"), "85.54 85.54 86.14 86.14"),
    (dict(method="BellowsQ"), "84.22 86.02 85.30 85.78"),
    (dict(method="CommonKV"), "81.08 66.02 49.88 –"),
    (dict(method="xKV"), "26.51 8.43 5.30 –"),
    (dict(method="OTT"), "77.95 – 81.45 –"),
    (dict(method="KIVI"), "75.42 – 77.59 –"),
    (dict(method="PolarQuant"), "51.93 – 4.22 –"),
], benchmark="BrowseComp-Plus", metric="judge score", direction="higher", prompt="Oracle, budget 32,768 tokens", evaluator="Benchmark judge", notes="All 830 queries. Dashes denote unavailable compression rates.")
table(9, "Table 5", [dict(model=m) for m in ["Llama-3.1-8B-Instruct","Mistral-7B-Instruct-v0.3","Qwen2.5-7B-Instruct"]], [
    (dict(method="BellowsE", protocol="Protocol B, ∼8×, keep 1/2"), "97.6 97.9 99.2"),
    (dict(method="Per-layer eviction", protocol="Protocol B, ∼8×, keep 1/8"), "94.7 94.9 98.3"),
    (dict(method="BellowsE", protocol="Protocol B, ∼16×, keep 1/4"), "96.1 96.4 97.9"),
    (dict(method="Per-layer eviction", protocol="Protocol B, ∼16×, keep 1/16"), "89.5 90.7 92.6"),
    (dict(method="BellowsQ×BellowsE", protocol="Protocol B, ∼30×, keep 1/2"), "97.5 97.9 99.2"),
    (dict(method="BellowsE", protocol="Protocol B, ∼30×, keep 1/8"), "92.5 93.8 95.0"),
    (dict(method="xKV+INT4+pooled SnapKV", protocol="Protocol B, ∼30×, keep 1/2"), "96.1 98.4 23.8"),
], benchmark="LongBench", metric="retention of full-cache accuracy", unit="%", direction="higher")
coverage("Protocol C Table 2 and Protocol B eviction comparison Table 5. LongBench Tables 1 and 4 have interleaved columns in the text. Also excludes rank ablation and decoding discussion.")
