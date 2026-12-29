# 9UjCKdjvkl  Under review as a conference paper at ICLR 2027

table(7, "Table 3", [
    {"benchmark":"Wiki2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"Reported tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"LLaMA-3.2-1B","method":"SGA-S 30BT (75%) + BF16"}, "12.4 54.7"),
    ({"model":"LLaMA-3.2-1B","method":"SGA-S 30BT (75%)+ GPTQ(W 4 )","weight_bits":"4"}, "13.1 53.8"),
    ({"model":"LLaMA-3.2-1B","method":"SGA-S 35BT (75%)+ GPTQ(W 4 )","weight_bits":"4"}, "13.0 54.1"),
    ({"model":"LLaMA-3.2-1B","method":"SGA-S 30BT (75%) + QAT 5BT (W 4 )","weight_bits":"4"}, "12.6 54.9"),
    ({"model":"LLaMA-3.2-3B","method":"SGA-S 30BT (75%) + BF16"}, "9.6 61.5"),
    ({"model":"LLaMA-3.2-3B","method":"SGA-S 30BT (75%)+ GPTQ(W 4 )","weight_bits":"4"}, "10.8 60.2"),
    ({"model":"LLaMA-3.2-3B","method":"SGA-S 35BT (75%)+ GPTQ(W 4 )","weight_bits":"4"}, "10.0 59.9"),
    ({"model":"LLaMA-3.2-3B","method":"SGA-S 30BT (75%) + QAT 5BT (W 4 )","weight_bits":"4"}, "9.8 61.6"),
    ({"model":"LLaMA-3.1-8B","method":"SGA-S 30BT (75%) + BF16"}, "7.9 66.0"),
    ({"model":"LLaMA-3.1-8B","method":"SGA-S 30BT (75%)+ GPTQ(W 4 )","weight_bits":"4"}, "8.2 65.3"),
    ({"model":"LLaMA-3.1-8B","method":"SGA-S 35BT (75%)+ GPTQ(W 4 )","weight_bits":"4"}, "8.2 65.2"),
    ({"model":"LLaMA-3.1-8B","method":"SGA-S 30BT (75%) + QAT 5BT (W 4 )","weight_bits":"4"}, "8.0 65.5"),
])

coverage("Table 3 includes the 75%-sparse BF16 checkpoints, both GPTQ training lengths and continued QAT. Sparsity-only comparisons and additional ablations are excluded.")
