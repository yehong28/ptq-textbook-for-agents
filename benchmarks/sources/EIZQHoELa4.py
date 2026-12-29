# EIZQHoELa4  Under review as a conference paper at ICLR 2027

table(7, "Table 1", [
    {"model":"WizardMath-v1.0 7B","benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"WizardMath-v1.0 13B","benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"MagicoderS-CL-7B","benchmark":"MBPP","evaluator":"EvalPlus","metric":"Pass@1","direction":"higher","unit":"%"},
    {"model":"WizardCoder-Py-V1.0-13B","benchmark":"MBPP","evaluator":"EvalPlus","metric":"Pass@1","direction":"higher","unit":"%"},
    {"model":"LLaVA-v1.5 7B","benchmark":"TextVQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"LLaVA-v1.5 13B","benchmark":"TextVQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Six-model average","benchmark":"Three domains","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Aligned"}, "55.3 59.4 70.1 69.8 59.6 63.1 62.9"),
    ({"method":"BitDelta"}, "51.1 58.4 68.5 66.9 56.9 60.3 60.4"),
    ({"method":"Delta-CoMe"}, "51.4 57.3 68.5 69.3 53.2 61.2 60.2"),
    ({"method":"DARE"}, "47.9 58.2 68.3 68.3 58.4 62.3 60.6"),
    ({"method":"ImPart"}, "46.9 54.6 66.7 69.0 58.8 62.4 59.7"),
    ({"method":"ADE −L"}, "51.5 58.4 69.3 70.6 59.7 62.9 62.1"),
    ({"method":"ADE (proposed)"}, "53.4 58.8 70.4 71.2 59.9 63.0 62.8"),
])

coverage("Table 1 covers the six aligned models and reported average. Section 4.1 provides model names, tasks and the MBPP metric. Adaptation, ablations and latency are excluded.")
