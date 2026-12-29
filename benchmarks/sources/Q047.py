# The case for 4-bit precision: k-bit Inference Scaling Laws
table(7, "Table 1", [
    dict(method="GPTQ", weight_bits="2"), dict(method="Float", weight_bits="3"),
], [
    (dict(group_size="1024"), "11.84 13.26"),
    (dict(group_size="256"), "10.00 10.38"),
    (dict(group_size="64"), "9.18 9.99"),
], model=None, benchmark="WikiText-2", metric="perplexity", direction="lower", notes="Model unspecified in Table 1")
coverage("Main-body Table 1 reports block size and WikiText-2 perplexity. Neither the table nor the surrounding discussion specifies a model. Scaling plots and appendices excluded.")
