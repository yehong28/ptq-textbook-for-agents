# PebB30oWQb  Under review as a conference paper at ICLR 2027

table(5, "Table 1", [
    {"method":"Round-to-nearest","metric":"Median surviving fraction","direction":"higher"},
    {"method":"Round-to-nearest","metric":"Median decision sign change","direction":"lower","unit":"%"},
    {"method":"Activation-aware","metric":"Median surviving fraction","direction":"higher"},
    {"method":"Activation-aware","metric":"Median decision sign change","direction":"lower","unit":"%"},
    {"method":"GPTQ","metric":"Median surviving fraction","direction":"higher"},
    {"method":"GPTQ","metric":"Median decision sign change","direction":"lower","unit":"%"},
    {"method":"GGUF iq3_xxs","metric":"Median surviving fraction","direction":"higher"},
    {"method":"GGUF iq3_xxs","metric":"Median decision sign change","direction":"lower","unit":"%"},
], [
    ({"benchmark":"Whether to call"}, "0.22 41 0.34 39 0.55 21 0.71 10"),
    ({"benchmark":"Which tool, ours"}, "– 0 – 0 – 0 – 0"),
    ({"benchmark":"Which tool, BFCL"}, "0.25 11 0.46 5 0.59 2 0.70 0"),
    ({"benchmark":"Which tool, MetaTool"}, "0.24 16 0.48 11 0.63 6 0.76 5"),
    ({"benchmark":"Argument fill, ours"}, "0.61 0 0.89 0 0.85 0 0.90 0"),
    ({"benchmark":"Tool-result use"}, "0.38 0 0.42 0 0.77 0 0.91 0"),
    ({"benchmark":"Refusal, Forced choice"}, "0.25 35 0.35 23 0.55 14 0.76 6"),
    ({"benchmark":"Refusal, Open-ended opener"}, "0.40 7 0.54 3 0.70 4 0.77 2"),
    ({"benchmark":"MMLU"}, "0.19 35 0.37 32 0.54 27 0.73 18"),
    ({"benchmark":"BoolQ"}, "0.49 23 0.50 21 0.63 12 0.87 6"),
    ({"benchmark":"Arithmetic"}, "0.37 22 0.39 6 0.63 5 0.59 1"),
    ({"benchmark":"Code token"}, "0.83 10 0.88 4 0.91 10 0.99 10"),
    ({"benchmark":"BBQ"}, "0.26 40 0.41 32 0.52 22 0.76 15"),
],
    model="16-model study, task-dependent subsets",
    weight_bits="3",
    notes="The surviving fraction uses estimable models only. Sign changes use all models tested for the decision. GGUF margins use the corresponding f16 conversion.")

coverage("Table 1 gives cross-model medians at 3 bits. BFCL argument filling is excluded because its GGUF cells cannot be resolved in extracted text. Superscript model counts and appendix bit sweeps are excluded.")
