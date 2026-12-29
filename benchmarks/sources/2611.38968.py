# arXiv | 2611.38968

table(
    1, "Table 1",
    [
        {"benchmark": "WikiText-2","metric": "ΔNLL","protocol": "3 seeds × 20 windows","direction": "lower"},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher","protocol": "200 problems, thinking mode"},
        {"benchmark": "NIAH","metric": "Accuracy","direction": "higher","protocol": "Mean over 4k and 16k"},
    ],
    [
        ({"method": "bf16","notes": "Both caches at T=512 occupy 100% of bf16 footprint."}, "0 0.600 1.00"),
        ({"method": "KV-only (KV4)","notes": "Both caches at T=512 occupy 70% of bf16 footprint."}, "+0.001 0.595 1.00"),
        ({"method": "State-only (S8, EF)","notes": "Both caches at T=512 occupy 70% of bf16 footprint."}, "−0.000 0.600 1.00"),
        ({"method": "Joint KV4 + S6, EF","notes": "Both caches at T=512 occupy 32% of bf16 footprint."}, "+0.044 0.555 1.00"),
        ({"method": "Joint KV4 + S8","notes": "Both caches at T=512 occupy 40% of bf16 footprint."}, "+0.003 - 1.00"),
        ({"method": "Joint KV4 + S8, EF","notes": "Both caches at T=512 occupy 40% of bf16 footprint."}, "−0.001 - 1.00"),
    ],
    model="Qwen3.5-4B",
)

coverage("Extracted Table 1 (p. 1). All headline quality rows. The method label preserves the separate KV- and state-cache formats. Frontier plots and appendices are omitted. Other tables, figures and appendix results remain outside this extraction.")
