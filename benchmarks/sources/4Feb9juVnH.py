# 4Feb9juVnH  Under review as a conference paper at ICLR 2027

table(7, "Table 1", [
    {"benchmark":"MATH-500","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-C","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Five benchmarks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"Ouro-1.4B","method":"Original","notes":"Speedup 1.00×, KV memory reduction 1.00×"}, "65.80 59.98 78.77 74.24 71.74 70.11"),
    ({"model":"Ouro-1.4B","method":"FlashLoop","notes":"Speedup 1.59×, KV memory reduction 5.85×"}, "65.40 60.67 79.61 74.33 72.38 70.48"),
    ({"model":"Ouro-1.4B-Thinking","method":"Original","notes":"Speedup 1.00×, KV memory reduction 1.00×"}, "46.80 62.03 81.65 72.61 72.45 67.11"),
    ({"model":"Ouro-1.4B-Thinking","method":"FlashLoop","notes":"Speedup 1.59×, KV memory reduction 5.85×"}, "46.20 61.69 80.39 72.38 70.51 66.23"),
    ({"model":"Ouro-2.6B","method":"Original","notes":"Speedup 1.00×, KV memory reduction 1.00×"}, "52.20 66.13 81.80 79.54 76.40 71.21"),
    ({"model":"Ouro-2.6B","method":"FlashLoop","notes":"Speedup 1.64×, KV memory reduction 6.06×"}, "52.80 65.10 82.56 79.58 75.37 71.08"),
    ({"model":"Ouro-2.6B-Thinking","method":"Original","notes":"Speedup 1.00×, KV memory reduction 1.00×"}, "59.00 66.21 83.47 78.22 76.09 72.60"),
    ({"model":"Ouro-2.6B-Thinking","method":"FlashLoop","notes":"Speedup 1.64×, KV memory reduction 6.06×"}, "55.60 67.38 83.94 79.25 75.03 72.24"),
    ({"model":"Huginn-3.5B","method":"Original","notes":"Speedup 1.00×, KV memory reduction 1.00×"}, "11.00 43.94 27.52 68.01 62.51 42.60"),
    ({"model":"Huginn-3.5B","method":"FlashLoop","notes":"Speedup 1.52×, KV memory reduction 5.18×"}, "13.40 44.45 25.70 67.95 62.35 42.77"),
])

table(7, "Table 2", [
    {"benchmark":"MATH-500","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-C","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Three benchmarks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Original"}, "65.80 59.98 78.77 68.18"),
    ({"method":"Loop-aware Sparse Attention"}, "69.00 60.24 77.48 68.91"),
    ({"method":"+ Cross-Loop Token-Sparse Updates"}, "66.60 60.07 79.23 68.63"),
    ({"method":"FlashLoop w/ Per-loop KIVI4"}, "64.40 59.87 77.10 67.12"),
    ({"method":"FlashLoop"}, "65.40 60.67 79.61 68.56"),
],
    model="Ouro-1.4B")

coverage("Tables 1–2 include the original and compressed models and component ablations. Speed and memory factors are noted beside each accuracy row. Table 3 alternative cache strategies and supplementary results are omitted.")
