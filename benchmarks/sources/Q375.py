# Q375  FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision

table(10, "Table 3", [
    {"metric":"RMSE","direction":"lower"},
], [
    ({"format":"FP16","method":"Baseline"}, "3.2e-4"),
    ({"format":"FP16","method":"FLASHATTENTION-2"}, "1.9e-4"),
    ({"format":"FP16","method":"FLASHATTENTION-3"}, "1.9e-4"),
    ({"format":"FP8 (e4m3)","method":"Baseline"}, "2.4e-2"),
    ({"format":"FP8 (e4m3)","method":"FLASHATTENTION-3"}, "9.1e-3"),
    ({"format":"FP8 (e4m3)","method":"FLASHATTENTION-3, No block quant"}, "9.3e-3"),
    ({"format":"FP8 (e4m3)","method":"FLASHATTENTION-3, No incoherent processing"}, "2.4e-2"),
],
    model="Attention",
    benchmark="Synthetic Q, K, V with outliers",
    protocol="N(0,1) + N(0,100) · Bernoulli(0.001), FP64 reference")

coverage("Table 3 gives the full FP16 and FP8 numerical-error panels. The hardware hierarchy, pipelining-only ablation and throughput plots are excluded.")
