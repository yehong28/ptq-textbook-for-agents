# 34VlQmtqkM  Under review as a conference paper at ICLR 2027

table(9, "Table 4", [
    {"method":"OWL"},
    {"method":"Ours"},
], [
    ({"model":"K2-Horizon-7B","protocol":"Sequential Wanda pruning, sparsity 50%","benchmark":"MMLU"}, "61.93 65.26"),
    ({"model":"K2-Horizon-7B","protocol":"Sequential Wanda pruning, sparsity 50%","benchmark":"BoolQ"}, "83.68 84.78"),
    ({"model":"K2-Horizon-7B","protocol":"Sequential Wanda pruning, sparsity 50%","benchmark":"OpenBookQA"}, "40.80 41.20"),
    ({"model":"Gemma-4-12B PT","protocol":"Sequential Wanda pruning, sparsity 60%","benchmark":"MMLU"}, "32.72 59.56"),
    ({"model":"Gemma-4-12B PT","protocol":"Sequential Wanda pruning, sparsity 60%","benchmark":"BoolQ"}, "58.07 66.99"),
    ({"model":"Gemma-4-12B PT","protocol":"Sequential Wanda pruning, sparsity 60%","benchmark":"OpenBookQA"}, "26.00 34.40"),
],
    metric="Accuracy",
    direction="higher",
    unit="%",
    split="test")

coverage("Table 4 reports actual test accuracies after pruning. Tables 1–3 on predicting accuracy and the supplementary experiments are omitted.")
