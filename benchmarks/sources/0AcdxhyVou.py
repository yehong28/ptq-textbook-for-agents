# 0AcdxhyVou  Under review as a conference paper at ICLR 2027

table(7, "Table 1", [
    {"weight_bits":"4","activation_bits":"4","kv_bits":"16","benchmark":"Wiki","metric":"Perplexity","direction":"lower"},
    {"weight_bits":"4","activation_bits":"4","kv_bits":"16","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"weight_bits":"4","activation_bits":"4","kv_bits":"4","benchmark":"Wiki","metric":"Perplexity","direction":"lower"},
    {"weight_bits":"4","activation_bits":"4","kv_bits":"4","benchmark":"C4","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"OSTQuant"}, "7.248 11.880 7.384 12.229"),
    ({"method":"OSTQuant + contiguous"}, "6.956 11.299 7.104 11.722"),
    ({"method":"OSTQuant + CAPQuant"}, "6.901 11.231 7.083 11.667"),
    ({"method":"QuaRot"}, "7.895 12.937 8.068 13.229"),
    ({"method":"QuaRot + contiguous"}, "7.157 11.650 7.293 11.898"),
    ({"method":"QuaRot + CAPQuant"}, "7.080 11.561 7.222 11.817"),
    ({"method":"SpinQuant"}, "7.287 12.098 7.358 12.215"),
    ({"method":"SpinQuant + contiguous"}, "7.148 11.639 7.230 11.782"),
    ({"method":"SpinQuant + CAPQuant"}, "7.110 11.616 7.183 11.710"),
],
    model="Llama-3-8B")

coverage("Table 1 includes Wiki and C4 perplexities with both KV settings. Relative reductions, ordering controls and additional models are omitted.")
