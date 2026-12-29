# 2407.08608  FlashAttention-3:

table(12, "Table 3", [
    {"metric":"RMSE","direction":"lower"},
], [
    ({"method":"Baseline FP16","format":"FP16"}, "3.2e-4"),
    ({"method":"FlashAttention-2 FP16","format":"FP16"}, "1.9e-4"),
    ({"method":"FlashAttention-3 FP16","format":"FP16"}, "1.9e-4"),
    ({"method":"Baseline FP8","format":"FP8 (e4m3)"}, "2.4e-2"),
    ({"method":"FlashAttention-3 FP8","format":"FP8 (e4m3)"}, "9.1e-3"),
    ({"method":"No block quant","format":"FP8 (e4m3)"}, "9.3e-3"),
    ({"method":"No incoherent processing","format":"FP8 (e4m3)"}, "2.4e-2"),
],
    model="Attention",
    benchmark="Synthetic outlier inputs",
    protocol="Gaussian inputs with a 0.1% high-variance component, page 11")

coverage("Table 3 includes FP16 and FP8 numerical errors including ablations. Throughput figures and pipelining measurements are excluded.")
