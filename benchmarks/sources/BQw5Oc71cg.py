# BQw5Oc71cg  Under review as a conference paper at ICLR 2027

table(7, "Table 1", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"Full precision"}, "9.72"),
],
    model="Qwen3-8B")

table(7, "Table 1", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower","kv_bits":"4"},
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower","kv_bits":"3"},
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower","kv_bits":"2"},
], [
    ({"method":"Identity"}, "11.36 15.29 38.08"),
    ({"method":"Random orthogonal"}, "9.77 10.18 14.22"),
    ({"method":"Normalized Hadamard"}, "9.77 10.06 258.29"),
    ({"method":"OSCAR"}, "9.77 10.19 13.74"),
    ({"method":"WUSH"}, "9.73 9.82 10.51"),
],
    model="Qwen3-8B",
    protocol="QuEST quantizer, YaRN factor 4")

coverage("Table 1 includes the full-precision reference in its caption and five transforms. Table 2 has interleaved columns in the text extraction and is excluded.")
