# Q206  1-Bit Wonder: Improving QAT Performance in the Low-Bit Regime through K-Means Quantization

table(6, "Table 1", [
    {"model":"4B","method":"bf16","weight_bits":"16"},
    {"model":"12B","method":"Nonlinear k-means QAT","weight_bits":"4"},
    {"model":"31B","method":"Nonlinear k-means QAT","weight_bits":"1"},
], [
    ({"benchmark":"MMLU"}, "33.21 50.86 51.61"),
    ({"benchmark":"HellaSwag"}, "50.16 55.41 54.70"),
    ({"benchmark":"PIQA"}, "74.97 76.88 77.20"),
    ({"benchmark":"ARC-C"}, "41.21 49.15 50.68"),
    ({"benchmark":"ARC-E"}, "71.34 75.25 77.27"),
    ({"benchmark":"MBPP"}, "19.00 26.40 30.00"),
    ({"benchmark":"HumanEval"}, "12.80 15.24 18.29"),
    ({"benchmark":"HumanEval Instruct"}, "26.22 35.98 42.68"),
    ({"benchmark":"GSM8K","shots":"5"}, "27.90 48.52 45.26"),
    ({"benchmark":"IFEVAL"}, "51.16 63.45 62.70"),
    ({"benchmark":"MMLU PRO COT"}, "9.86 17.00 17.71"),
    ({"benchmark":"AidanBench"}, "88.08 147.48 167.83"),
],
    metric="Score",
    direction="higher",
    protocol="Memory-matched scaling")

coverage("Table 1 includes all generative and log-probability evaluations. Microbenchmarks, generation timing and appendices are omitted.")
