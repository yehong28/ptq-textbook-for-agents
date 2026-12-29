# Q552 | Outlier-Efficient Hopfield Layers for Large Transformer-Based Models

table(
    6, "Table 1",
    [
        {"metric": "Avg. kurtosis","direction": "lower"},
        {"metric": "Max inf. norm","direction": "lower"},
        {"format": "FP16"},
        {"format": "W8A8","weight_bits": "8","activation_bits": "8"},
    ],
    [
        ({"method": "Vanilla"}, "418.724±0.814 255.859±0.004 6.237±0.001 7.154±0.009"),
        ({"method": "OutEffHop"}, "26.564±0.022 33.618±0.000 6.209±0.001 6.295±0.001"),
        ({"method": "Clipped Softmax"}, "14.210±0.003 33.619±0.001 6.118±0.002 6.189±0.001"),
        ({"method": "Clipped OutEffHop"}, "11.839±0.001 30.107±0.001 6.133±0.000 6.199±0.001"),
        ({"method": "Gated Attention"}, "17.779±0.014 34.082±0.000 6.230±0.001 6.299±0.003"),
        ({"method": "Gated OutEffHop"}, "15.625±0.012 32.777±0.000 6.214±0.001 6.279±0.003"),
    ],
    model="BERT-base-uncased",
    benchmark="Bookcorpus + wiki40b/en",
    metric="MLM perplexity",
    direction="lower",
    split="validation",
)

table(
    6, "Table 1",
    [
        {"metric": "Avg. kurtosis","direction": "lower"},
        {"metric": "Max inf. norm","direction": "lower"},
        {"format": "FP16"},
        {"format": "W8A8","weight_bits": "8","activation_bits": "8"},
    ],
    [
        ({"method": "Vanilla"}, "23341.513±27.363 92.786±0.002 15.974±0.001 42.012±19.514"),
        ({"method": "OutEffHop"}, "21.542±0.000 13.302±0.001 15.916±0.002 16.429±0.013"),
        ({"method": "Clipped Softmax"}, "9731.110±0.000 43.803±0.000 16.042±0.000 30.825±0.330"),
        ({"method": "Clipped OutEffHop"}, "24127.332±0.000 67.602±0.000 16.118±0.000 29.269±0.184"),
        ({"method": "Gated Attention"}, "90.321±0.000 13.704±0.000 15.677±0.000 16.236±0.074"),
        ({"method": "Gated OutEffHop"}, "11.449±0.000 7.568±0.000 15.751±0.000 16.148±0.005"),
    ],
    model="OPT-125m",
    benchmark="Bookcorpus + wiki40b/en",
    metric="CLM perplexity",
    direction="lower",
    split="validation",
)

table(
    6, "Table 1",
    [
        {"metric": "Avg. kurtosis","direction": "lower"},
        {"metric": "Max inf. norm","direction": "lower"},
        {"format": "FP16"},
        {"format": "W8A8","weight_bits": "8","activation_bits": "8"},
    ],
    [
        ({"method": "Vanilla"}, "37.104±0.000 272.198±0.000 76.810±0.000 74.935±0.046"),
        ({"method": "OutEffHop"}, "31.601±0.001 249.163±0.000 76.788±0.000 76.313±0.012"),
        ({"method": "Clipped Softmax"}, "33.868±0.00 257.613±0.00 76.612±0.000 75.179±0.013"),
        ({"method": "Clipped OutEffHop"}, "24.642±0.000 196.199±0.001 76.871±0.001 76.083±0.007"),
        ({"method": "Gated Attention"}, "45.145±0.864 269.279±1.426 69.922±2.436 67.479±1.447"),
        ({"method": "Gated OutEffHop"}, "21.979±0.254 60.169±1.153 74.089±2.585 73.958±3.126"),
    ],
    model="ViT",
    benchmark="ImageNet-1k",
    metric="Top-1 accuracy",
    direction="higher",
    split="validation",
)

table(
    6, "Table 1",
    [
        {"metric": "Avg. kurtosis","direction": "lower"},
        {"metric": "Max inf. norm","direction": "lower"},
        {"format": "FP16"},
        {"format": "W8A8","weight_bits": "8","activation_bits": "8"},
    ],
    [
        ({"method": "Vanilla"}, "2.954±0.063 5.048±0.232 0.360±0.008 0.362±0.000"),
        ({"method": "OutEffHop"}, "2.897±0.011 4.565±0.209 0.360±0.004 0.355±0.000"),
        ({"method": "Clipped Softmax"}, "2.995±0.05 4.890±0.17 0.553±0.03 0.591±0.000"),
        ({"method": "Clipped OutEffHop"}, "2.864±0.06 4.145±0.23 0.506±0.05 0.517±0.000"),
        ({"method": "Gated Attention"}, "2.487±0.017 4.277±0.163 0.380±0.006 0.375±0.000"),
        ({"method": "Gated OutEffHop"}, "2.459±0.041 4.240±0.155 0.376±0.007 0.367±0.000"),
    ],
    model="STanHop-Net",
    benchmark="ETTh1",
    metric="MSE",
    direction="lower",
    split="validation",
)

coverage("Extracted Table 1 (p. 6). Table 1 retains reported uncertainty and outlier statistics. The language benchmark label records the pair of corpora listed for the language models in the datasets section. Parameter counts and the second forecasting table are omitted. Other tables, figures and appendix results remain outside this extraction.")
