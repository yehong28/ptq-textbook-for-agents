# Fixing the Errors That Flip Answers: Output-Weighted Low-Rank Correction for Quantized Vision-Language Models
dis = [dict(benchmark=x, metric="teacher disagreement", direction="lower") for x in ["POPE","MME"]]
table(7, "Table 3", [dict(c, method=m) for m in ["AWQ","MBQ","QIG"] for c in dis], [
    (dict(protocol="none", effective_bits="3.16"), "3.84 11.75 3.42 10.66 4.47 10.95"),
    (dict(protocol="+ act.-weighted", effective_bits="3.55"), "2.42 9.80 2.16 9.00 2.05 10.83"),
    (dict(protocol="+ OQER", effective_bits="3.55"), "1.55 7.86 1.52 7.99 1.50 8.93"),
], model="LLaVA-1.5-7B", weight_bits="3", group_size="128", unit="%", calibration="Corrections at rank 64 across all layers, mean over three seeds")
table(7, "Table 4", dis + [dict(benchmark="POPE",metric="accuracy"),dict(benchmark="POPE",metric="F1"),dict(benchmark="MME",metric="per-question accuracy")], [
    (dict(model="LLaVA-1.5-7B", method="AWQ-style", effective_bits="3.16", weight_bits="3", group_size="128"), "3.84 11.75 84.66 82.70 74.98"),
    (dict(model="LLaVA-1.5-7B", method="AWQ-style + act.-weighted", effective_bits="3.55", weight_bits="3", group_size="128"), "2.42 9.80 85.46 84.01 74.96"),
    (dict(model="LLaVA-1.5-7B", method="AWQ-style + OQER", effective_bits="3.55", weight_bits="3", group_size="128"), "1.55 7.86 85.55 84.18 75.89"),
    (dict(model="LLaVA-1.5-7B", method="FP16 reference", effective_bits="16"), "0 0 85.90 84.59 78.56"),
    (dict(model="LLaVA-1.5-13B", method="AWQ-style", effective_bits="3.16", weight_bits="3", group_size="128"), "2.37 10.61 85.28 83.53 76.03"),
    (dict(model="LLaVA-1.5-13B", method="AWQ-style + act.-weighted", effective_bits="3.47", weight_bits="3", group_size="128"), "2.00 8.09 85.31 83.55 75.67"),
    (dict(model="LLaVA-1.5-13B", method="AWQ-style + OQER", effective_bits="3.47", weight_bits="3", group_size="128"), "1.68 7.09 85.71 84.09 75.60"),
    (dict(model="LLaVA-1.5-13B", method="FP16 reference", effective_bits="16"), "0 0 85.56 83.87 77.46"),
    (dict(model="Qwen2.5-VL-7B", method="AWQ-style", effective_bits="3.16", weight_bits="3", group_size="128"), "2.70 7.46 86.44 84.73 86.02"),
    (dict(model="Qwen2.5-VL-7B", method="AWQ-style + act.-weighted", effective_bits="3.55", weight_bits="3", group_size="128"), "2.54 6.54 86.30 84.51 86.68"),
    (dict(model="Qwen2.5-VL-7B", method="AWQ-style + OQER", effective_bits="3.55", weight_bits="3", group_size="128"), "1.67 6.15 87.28 85.87 87.01"),
    (dict(model="Qwen2.5-VL-7B", method="FP16 reference", effective_bits="16"), "0 0 87.54 86.22 87.83"),
], unit="%", direction="higher", calibration="Mean over three calibration seeds for corrections", notes="POPE spans three splits.")
coverage("Tables 3–4, disagreement across quantizers and quality across backbones. Excludes design axes, net recovery ablations and appendix.")
