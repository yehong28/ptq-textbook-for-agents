# Coverage-Based Calibration for Post-Training Quantization via Weighted Set Cover over Outlier Channels
cols = [dict(benchmark=b,shots=n,metric="accuracy",direction="higher",unit="%") for b,n in
        [("MMLU","5"),("ARC-Challenge","25"),("HellaSwag","10"),("WinoGrande","5")]]
table(7, "Table 1", cols + [dict(benchmark="WikiText-2", metric="perplexity",direction="lower")], [
    (dict(model="LLaMA-2-7B", method="FP16"), "46.0 53.1 78.6 72.1 5.47"),
    (dict(model="LLaMA-2-7B", method="AWQ", weight_bits="4", format="INT4", group_size="128", calibration="Random, K=128"), "44.2 51.3 77.1 70.8 5.68"),
    (dict(model="LLaMA-2-7B", method="AWQ", weight_bits="4", format="INT4", group_size="128", calibration="Max-PPL, K=128"), "44.5 51.0 77.0 70.5 5.71"),
    (dict(model="LLaMA-2-7B", method="AWQ", weight_bits="4", format="INT4", group_size="128", calibration="Max-ActVar, K=128"), "44.8 51.6 77.4 71.0 5.63"),
    (dict(model="LLaMA-2-7B", method="AWQ", weight_bits="4", format="INT4", group_size="128", calibration="Stratified, K=128"), "44.6 51.5 77.3 70.9 5.64"),
    (dict(model="LLaMA-2-7B", method="AWQ", weight_bits="4", format="INT4", group_size="128", calibration="COVERCAL, K=128"), "45.4 52.5 78.0 71.6 5.53"),
    (dict(model="LLaMA-3-8B", method="FP16"), "65.3 59.4 82.1 77.3 6.14"),
    (dict(model="LLaMA-3-8B", method="AWQ", weight_bits="4", format="INT4", group_size="128", calibration="Random, K=128"), "63.1 57.2 80.5 75.8 6.42"),
    (dict(model="LLaMA-3-8B", method="AWQ", weight_bits="4", format="INT4", group_size="128", calibration="Max-PPL, K=128"), "63.4 57.0 80.3 75.5 6.45"),
    (dict(model="LLaMA-3-8B", method="AWQ", weight_bits="4", format="INT4", group_size="128", calibration="Max-ActVar, K=128"), "63.8 57.6 80.8 76.1 6.38"),
    (dict(model="LLaMA-3-8B", method="AWQ", weight_bits="4", format="INT4", group_size="128", calibration="Stratified, K=128"), "63.5 57.4 80.7 76.0 6.39"),
    (dict(model="LLaMA-3-8B", method="AWQ", weight_bits="4", format="INT4", group_size="128", calibration="COVERCAL, K=128"), "64.6 58.7 81.5 76.9 6.22"),
    (dict(model="Mistral-7B", method="FP16"), "62.5 61.2 83.3 76.8 5.25"),
    (dict(model="Mistral-7B", method="AWQ", weight_bits="4", format="INT4", group_size="128", calibration="Random, K=128"), "60.8 59.5 81.9 75.4 5.48"),
    (dict(model="Mistral-7B", method="AWQ", weight_bits="4", format="INT4", group_size="128", calibration="Max-PPL, K=128"), "61.0 59.3 81.7 75.2 5.51"),
    (dict(model="Mistral-7B", method="AWQ", weight_bits="4", format="INT4", group_size="128", calibration="Max-ActVar, K=128"), "61.3 59.8 82.1 75.6 5.44"),
    (dict(model="Mistral-7B", method="AWQ", weight_bits="4", format="INT4", group_size="128", calibration="Stratified, K=128"), "61.1 59.7 82.0 75.5 5.45"),
    (dict(model="Mistral-7B", method="AWQ", weight_bits="4", format="INT4", group_size="128", calibration="COVERCAL, K=128"), "62.0 60.7 82.8 76.3 5.31"),
], notes="Caption reports three seeds. Section 5 describes the random baseline as averaged over five seeds.")
table(7, "Section 5.2, Budget Efficiency", cols[:1], [
    (dict(calibration="COVERCAL, K=64"), "64.0"),
    (dict(calibration="Random, K=256"), "63.8"),
], model="LLaMA-3-8B", method="AWQ", weight_bits="4",format="INT4",group_size="128")
table(8, "Table 2", [dict(metric="Channel coverage"),dict(metric="Weighted coverage")], [
    (dict(method="Random"), "16.8 14.7"),
    (dict(method="Max-PPL"), "9.9 8.6"),
    (dict(method="Max-ActVar"), "10.4 9.7"),
    (dict(method="COVERCAL"), "26.9 24.8"),
], benchmark="Outlier channels",model=None, unit="%",direction="higher",calibration="K=128",notes="Model unspecified in Table 2.")
coverage("Both main tables and the budget comparison in Section 5.2. Supplementary GPTQ, 13B and ablation tables excluded.")
