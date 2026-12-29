# Evaluating Quantized Large Language Models
stats = ["AbsMax","Std","Kurtosis"]
types = ["Weight", "Activation", "KV Cache"]
table(6, "Table 3", [dict(benchmark="Weight statistics" if t=="Weight" else "pile-val",
      metric=t+" "+m) for t in types for m in stats], [
    (dict(model="OPT-1.3B"), "0.27 0.02 13.16 31.20 0.72 544.97 11.49 1.88 7.53"),
    (dict(model="OPT-6.7B"), "0.16 0.02 8.74 44.55 0.72 1562.67 10.25 1.71 6.38"),
    (dict(model="OPT-66B"), "0.11 0.01 5.19 64.36 0.71 4945.32 13.22 2.91 7.40"),
    (dict(model="LLaMA2-7B"), "0.54 0.02 4.93 27.11 0.30 1167.38 11.99 0.98 14.58"),
    (dict(model="LLaMA2-70B"), "0.52 0.02 4.83 27.02 0.22 1279.15 11.22 1.07 10.79"),
], method="Tensor statistics", protocol="Average across all layers")
table(6, "Table 4", [dict(benchmark="Linear layer statistics",metric=t+" "+m)
      for t in ["Q","K","V","O","Gate","Up","Down"] for m in ["Kurtosis","Std"]], [
    (dict(model="LLaMA2-7B", method="Weight statistics"), "6.95 0.02 5.37 0.02 3.33 0.02 8.00 0.02 3.66 0.02 3.32 0.02 3.80 0.02"),
    (dict(model="LLaMA2-7B", method="Activation statistics"), "164.08 0.42 164.08 0.42 164.08 0.42 246.94 0.11 15.37 0.28 15.37 0.28 1.54e5 0.21"),
    (dict(model="LLaMA2-13B", method="Weight statistics"), "7.55 0.02 5.85 0.02 3.35 0.02 7.87 0.02 3.43 0.02 3.15 0.02 4.03 0.02"),
    (dict(model="LLaMA2-13B", method="Activation statistics"), "185.16 0.40 185.16 0.40 185.16 0.40 132.78 0.12 24.16 0.27 24.16 0.27 3.84e5 0.14"),
    (dict(model="LLaMA2-70B", method="Weight statistics"), "5.53 0.01 6.75 0.02 3.22 0.01 8.66 0.01 3.25 0.02 3.08 0.01 3.68 0.01"),
    (dict(model="LLaMA2-70B", method="Activation statistics"), "303.04 0.28 303.04 0.28 303.04 0.28 118.70 0.09 141.58 0.25 141.58 0.25 3.59e5 0.14"),
])
fp = dict(method="FP16", weight_bits="16", format="FP16")
awq = dict(method="AWQ", weight_bits="3")
sq = dict(method="SmoothQuant", weight_bits="4", activation_bits="4")
table(6, "Table 5", [
    fp, dict(method="RTN",weight_bits="3"), awq, dict(method="RTN",weight_bits="2"),
    dict(method="AWQ",weight_bits="2"), dict(method="RTN",weight_bits="4",activation_bits="4"), sq,
], [
    (dict(model="LLaMA2-7B"), "73.32 66.41 69.63 0.00 0.00 4.31 25.56"),
    (dict(model="LLaMA2-70B"), "78.96 76.46 78.73 16.96 0.00 0.04 38.11"),
], benchmark="LAMBADA", metric="accuracy", direction="higher")
table(9, "Table 6", [
    fp, dict(method="W8",weight_bits="8"), dict(method="W4",weight_bits="4"),
    dict(method="W3",weight_bits="3"), awq, dict(method="W8A8",weight_bits="8",activation_bits="8"),
    dict(method="W4A8",weight_bits="4",activation_bits="8"), dict(method="W4A4",weight_bits="4",activation_bits="4"),
    sq, dict(method="KV8",kv_bits="8"), dict(method="KV4",kv_bits="4"), dict(method="KV3",kv_bits="3"),
], [
    (dict(model="LLaMA2-13B-chat", protocol="Turn 1"), "5.72 5.95 5.74 5.38 5.71 5.83 5.88 1.00 2.34 5.84 5.86 5.53"),
    (dict(model="LLaMA2-13B-chat", protocol="Turn 2"), "5.05 5.31 4.65 4.26 4.19 5.12 4.97 1.00 1.51 5.04 4.38 3.85"),
    (dict(model="LLaMA2-70B-chat", protocol="Turn 1"), "6.26 6.49 5.91 5.86 6.38 6.17 6.11 1.00 2.09 6.41 6.30 6.25"),
    (dict(model="LLaMA2-70B-chat", protocol="Turn 2"), "5.99 5.83 5.55 5.12 5.44 5.86 5.86 1.00 1.56 5.91 6.03 5.66"),
], benchmark="MT-bench", evaluator="GPT-4", metric="GPT-4 score", direction="higher")
coverage("Main-body Tables 3–6. Tables 1–2 describe findings and coverage. Tables 3–4 are diagnostics, Table 5 gives LAMBADA and Table 6 separates dialogue turns. Figures and appendix tables excluded.")
