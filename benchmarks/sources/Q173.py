# Q173  EntroKV: Entropy-Guided Dynamic Budget Allocation for KV-Cache Compression

table(5, "Table 1", [
    {"model":"Llama-3.1-8B-Instruct","benchmark":"LongBench","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama-3.1-8B-Instruct","benchmark":"RULER-4K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama-3.1-8B-Instruct","benchmark":"RULER-16K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Qwen2.5-7B-Instruct","benchmark":"LongBench","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Qwen2.5-7B-Instruct","benchmark":"RULER-4K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Qwen2.5-7B-Instruct","benchmark":"RULER-16K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Qwen3-8B","benchmark":"LongBench","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Qwen3-8B","benchmark":"RULER-4K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Qwen3-8B","benchmark":"RULER-16K","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"FULL CACHE"}, "48.26±0.15 95.64±0.07 91.73±0.20 48.47±0.36 94.61±0.05 90.83±0.15 49.68±0.17 95.33±0.12 93.12±0.13"),
    ({"method":"SNAPKV"}, "47.01±0.18 86.91±0.05 90.88±0.08 47.34±0.24 93.01±0.11 89.21±0.16 48.25±0.10 93.47±0.08 91.21±0.08"),
    ({"method":"ENTRO-SNAPKV"}, "48.15±0.15 89.33±0.27 91.63±0.30 48.13±0.18 93.38±0.10 89.37±0.22 49.05±0.08 95.26±0.08 92.89±0.11"),
    ({"method":"CAM"}, "47.31±0.11 83.70±0.15 67.18±0.15 46.93±0.16 91.97±0.14 84.67±0.12 48.84±0.15 93.58±0.10 91.24±0.07"),
    ({"method":"ENTRO-CAM"}, "49.02±0.13 89.21±0.17 91.57±0.11 48.77±0.11 94.34±0.14 90.53±0.19 49.55±0.14 95.35±0.09 92.99±0.12"),
    ({"method":"D2O"}, "47.81±0.20 85.88±0.16 74.71±0.19 41.23±0.24 87.68±0.14 82.67±0.21 48.51±0.10 93.31±0.03 91.41±0.09"),
    ({"method":"ENTRO-D2O"}, "49.11±0.21 88.51±0.21 90.87±0.19 45.89±0.15 91.08±0.24 86.42±0.27 49.73±0.10 95.21±0.03 93.09±0.05"),
],
    protocol="Retention ratio ≤0.3 compared with full cache")

coverage("Table 1 includes all reported means and uncertainties across benchmarks and models. Budget-allocation ablation results are excluded.")
