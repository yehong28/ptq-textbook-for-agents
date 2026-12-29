# 2402.10076  QUICK: Quantization-aware Interleaving and

table(8, "Table 1", [
    {"method":"FP16"},
    {"method":"AWQ"},
    {"method":"QUICK"},
], [
    ({"model":"Vicuna-13B"}, "985.2 1030.4 1308.6"),
    ({"model":"Llama-2-70B","notes":"FP16 ran out of memory."}, "- 224.3 290.2"),
],
    benchmark="vLLM token generation",
    hardware="A6000 GPU, i9-13900K, 128GB RAM",
    metric="Throughput",
    direction="higher",
    unit="tokens/s")

coverage("Table 1 includes both throughput rows, with the FP16 out-of-memory result marked missing. Percentage speedups and plots are excluded.")
