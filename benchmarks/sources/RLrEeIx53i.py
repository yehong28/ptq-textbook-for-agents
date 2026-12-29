# RLrEeIx53i  Under review as a conference paper at ICLR 2027

table(8, "Table 2", [
    {"metric":"Prefill latency","direction":"lower","unit":"ms"},
    {"metric":"Decode latency","direction":"lower","unit":"ms"},
    {"metric":"Peak memory","direction":"lower","unit":"MB"},
], [
    ({"method":"Per-Channel"}, "1648.9 4257.9 2563.5"),
    ({"method":"Per-Group (g = 128)","group_size":"128"}, "1657.5 4319.4 2615.6"),
    ({"method":"LRSR"}, "1657.1 4321.7 2565.3"),
],
    benchmark="CUDA-graph replay",
    model="Qwen3-4B",
    format="INT4",
    hardware="Single consumer GPU",
    protocol="4096-token prefill, 128-token decode")

coverage("Table 2 includes both latency measures and peak memory. Relative memory overhead and plotted quality metrics are excluded.")
