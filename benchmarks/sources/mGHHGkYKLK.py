# PRISM: A Geometric Risk Bound for Decomposing Drift into Scale, Shape, and Head
table(6, "Table 1", [dict(metric=m) for m in ("ρT", "ρP", "Ω", "δ", "γ", "PRISM B", "|∆R|")], [
    (dict(method="FP16"), "138.95 138.97 0.9999 6.0918 0 6.0918 0.0017"),
    (dict(method="Q8_0", format="GGUF"), "138.95 139.17 0.9989 17.0010 5.9609 22.9620 0.0002"),
    (dict(method="Q6_K", format="GGUF"), "138.95 139.82 0.9946 37.9361 18.7745 56.7106 0.0049"),
    (dict(method="Q5_K_M", format="GGUF"), "138.95 139.93 0.9913 48.2559 18.7916 67.0475 0.0045"),
    (dict(method="Q4_K_M", format="GGUF"), "138.95 140.35 0.9765 79.1674 18.8939 98.0613 0.0356"),
    (dict(method="Q3_K_M", format="GGUF"), "138.95 140.32 0.9414 124.9549 18.8431 143.7980 0.0808"),
    (dict(method="Q2_K", format="GGUF"), "138.95 143.86 0.7751 248.1663 19.5549 267.7212 0.3658"),
    (dict(method="INT8"), "138.95 139.09 0.9881 56.1660 0 56.1660 0.0265"),
    (dict(method="NF4"), "138.95 144.15 0.9125 155.3570 0 155.3570 0.0750"),
    (dict(method="FP4"), "138.95 138.10 0.9197 145.0905 0 145.0905 0.1306"),
    (dict(method="GPTQ-4bit", weight_bits="4"), "138.95 140.36 0.9299 136.6923 0 136.6923 0.1422"),
], model="Llama-3.1-8B", benchmark="MMLU", protocol="Identity alignment (W=I)")

table(9, "Table 2", [dict(benchmark=b, metric=m, direction=d) for m,d in (("Ω", "higher"), ("|∆R|", "lower")) for b in ("ARC", "MMLU", "SQuAD", "TriviaQA", "GSM8K")], [
    (dict(method="No regularization"), "0.916 0.943 0.923 0.759 0.991 0.029 0.134 1.337 2.583 0.134"),
    (dict(method="Replay (λ=0.01)"), "0.918 0.945 0.935 0.781 0.996 0.011 0.103 1.191 2.388 0.126"),
    (dict(method="Shape regularizer (λ=1.0)"), "0.932 0.954 0.948 0.821 1.000 0.020 0.112 1.054 2.124 0.097"),
], model="Llama-3.1-8B", training="TruthfulQA LoRA with frozen head", protocol="Identity alignment (W=I), step 300")
coverage("Main Tables 1–2. Includes per-variant MMLU geometry and step-300 regularization comparisons. The across-row correlation, text aggregates, figures and appendix are excluded.")
