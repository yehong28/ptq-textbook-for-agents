# BhYm577QTB  Under review as a conference paper at ICLR 2027

table(9, "Table 4", [
    {"benchmark":"WikiText2","metric":"Perplexity","direction":"lower","protocol":"Rank 32"},
    {"benchmark":"WikiText2","metric":"Perplexity","direction":"lower","protocol":"Rank 64"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower","protocol":"Rank 32"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower","protocol":"Rank 64"},
], [
    ({"method":"Oracle"}, "12.46 12.19 20.16 19.83"),
    ({"method":"+ Estimator"}, "12.51 12.22 20.23 19.90"),
    ({"method":"+ Prefetch"}, "12.48 12.21 20.29 19.98"),
    ({"method":"+ Quant."}, "12.48 12.21 20.29 19.96"),
],
    model="Qwen3-4B-Instruct-2507",
    weight_bits="2",
    format="QuIP#")

coverage("Table 4 covers both ranks and the four compensator ablations. Table 2 has interleaved model and rank headers. The main benchmark, assignment diagnostic and latency are omitted.")
