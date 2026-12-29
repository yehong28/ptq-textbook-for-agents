# 2408.11743  MARLIN: Mixed-Precision Auto-Regressive

table(10, "Table 1", [
    {"method":"Baseline"},
    {"method":"INT4"},
    {"method":"INT4 + 2:4"},
], [
    ({"benchmark":"MMLU","shots":"5"}, "47.88 43.59 48.81"),
    ({"benchmark":"WinoGrande","shots":"5"}, "71.82 68.75 73.09"),
    ({"benchmark":"ARC-Challenge","shots":"25"}, "51.19 48.55 53.67"),
    ({"benchmark":"MMLU, WinoGrande and ARC-Challenge","metric":"Mean accuracy"}, "56.96 53.63 58.52"),
],
    model="Llama-2-7B",
    metric="Accuracy",
    direction="higher",
    unit="%",
    notes="INT4 + 2:4 includes additional distillation on synthetic data.")

coverage("Table 1 includes all three tasks and the reported mean. Speedup and kernel plots are excluded.")
