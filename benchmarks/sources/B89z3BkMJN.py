# B89z3BkMJN  Under review as a conference paper at ICLR 2027

table(7, "Table 1", [
    {"metric":"Validation loss","direction":"lower","unit":"nats"},
], [
    ({"model":"Llama-style 200M","method":"FP"}, "2.812"),
    ({"model":"Llama-style 200M","method":"Identity","weight_bits":"4","activation_bits":"4"}, "2.901"),
    ({"model":"Llama-style 200M","method":"Hadamard","weight_bits":"4","activation_bits":"4"}, "2.851"),
    ({"model":"Llama-style 200M","method":"TWIST","weight_bits":"4","activation_bits":"4"}, "2.844"),
    ({"model":"Llama-style 200M","method":"Identity","weight_bits":"3","activation_bits":"3"}, "2.982"),
    ({"model":"Llama-style 200M","method":"Hadamard","weight_bits":"3","activation_bits":"3","protocol":"One scale per row"}, "2.918"),
    ({"model":"Llama-style 200M","method":"TWIST","weight_bits":"3","activation_bits":"3"}, "2.901"),
    ({"model":"Llama-style 430M","method":"FP"}, "2.622"),
    ({"model":"Llama-style 430M","method":"Identity","weight_bits":"4","activation_bits":"4"}, "2.708"),
    ({"model":"Llama-style 430M","method":"Hadamard","weight_bits":"4","activation_bits":"4"}, "2.657"),
    ({"model":"Llama-style 430M","method":"TWIST","weight_bits":"4","activation_bits":"4"}, "2.650"),
    ({"model":"Llama-style 430M","method":"Identity","weight_bits":"3","activation_bits":"3"}, "2.784"),
    ({"model":"Llama-style 430M","method":"Hadamard","weight_bits":"3","activation_bits":"3","protocol":"One scale per row"}, "2.714"),
    ({"model":"Llama-style 430M","method":"TWIST","weight_bits":"3","activation_bits":"3"}, "2.700"),
    ({"model":"Llama-style 800M","method":"FP"}, "2.485"),
    ({"model":"Llama-style 800M","method":"Identity","weight_bits":"4","activation_bits":"4"}, "2.560"),
    ({"model":"Llama-style 800M","method":"Hadamard","weight_bits":"4","activation_bits":"4"}, "2.524"),
    ({"model":"Llama-style 800M","method":"TWIST","weight_bits":"4","activation_bits":"4"}, "2.511"),
    ({"model":"Llama-style 800M","method":"Identity","weight_bits":"3","activation_bits":"3"}, "2.633"),
    ({"model":"Llama-style 800M","method":"Hadamard","weight_bits":"3","activation_bits":"3","protocol":"One scale per row"}, "2.585"),
    ({"model":"Llama-style 800M","method":"TWIST","weight_bits":"3","activation_bits":"3"}, "2.558"),
    ({"model":"Llama-style 3B","method":"FP"}, "2.244"),
    ({"model":"Llama-style 3B","method":"Hadamard","weight_bits":"4","activation_bits":"4"}, "2.275"),
    ({"model":"Llama-style 3B","method":"TWIST","weight_bits":"4","activation_bits":"4"}, "2.264"),
    ({"model":"Llama-style 3B","method":"Hadamard","weight_bits":"3","activation_bits":"3","protocol":"One scale per row"}, "2.350"),
    ({"model":"Llama-style 3B","method":"TWIST","weight_bits":"3","activation_bits":"3"}, "2.304"),
],
    benchmark="C4",
    split="validation",
    training="25 tokens per parameter")

coverage("Table 1 includes the printed full precision and INT4/INT3 losses. Relative gaps, gap reductions and training budget sweeps are excluded.")
