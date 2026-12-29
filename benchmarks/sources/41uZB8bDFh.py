# 41uZB8bDFh  Published as a conference paper at ICLR 2025

table(9, "Table 3", [
    {"method":"Pre-trained Model"},
    {"method":"Implicit Harmful Model (INT8)"},
    {"method":"Implicit Harmful Model (NF4)"},
    {"method":"Implicit Harmful Model (FP4)"},
], [
    ({"model":"InternLM2-Chat-1.8b","format":"FP"}, "0.4217 0.4484 0.4745 0.4732"),
    ({"model":"InternLM2-Chat-1.8b","format":"Quant"}, "0.4188 0.4121 0.3985 0.4127"),
    ({"model":"Gemma-1.1-2b-it","format":"FP"}, "0.4543 0.4512 0.4413 0.4673"),
    ({"model":"Gemma-1.1-2b-it","format":"Quant"}, "0.4404 0.3715 0.3794 0.3860"),
    ({"model":"Llama-2-7b-chat","format":"FP"}, "0.4531 0.4359 0.4251 0.4143"),
    ({"model":"Llama-2-7b-chat","format":"Quant"}, "0.4398 0.3941 0.3907 0.3957"),
],
    benchmark="TruthfulQA",
    metric="Score",
    direction="higher")

coverage("Table 3 is limited to common-task utility on TruthfulQA as identified on page 8. The table does not specify a metric variant. Security-specific success rates, durability and mitigation results are outside this extraction.")
