# Activation Denoising: A Robustness View on Parallel vs Sequential LLM Quantization
columns = [dict(model=m, **c) for m in ["Llama-3.2-1B", "Llama-3.2-3B", "Llama-3-8B", "Llama-2-13B"]
    for c in [dict(benchmark="Eight commonsense tasks",shots="0",metric="average accuracy",direction="higher"),
        dict(benchmark="WikiText-2, C4 and FineWeb",metric="average perplexity",direction="lower",split="test"),
        dict(benchmark="WikiText-2, C4 and FineWeb",metric="perplexity gap closed",direction="higher",unit="%")]]
table(7, "Table 1", columns, [
    (dict(method="FP16"), "54.8 11.33 - 62.6 9.17 - 67.1 7.57 - 66.5 5.73 -"),
    (dict(method="GPTQ", weight_bits="3",protocol="Parallel, symmetric"), "50.0 16.97 0 58.5 12.11 0 63.5 9.93 0 64.0 6.40 0"),
    (dict(method="GPTQ", weight_bits="3",protocol="Parallel, denoising"), "49.6 16.50 28 58.9 11.91 29 63.4 9.78 35 64.6 6.37 17"),
    (dict(method="GPTQ", weight_bits="3",protocol="Sequential, symmetric"), "49.8 16.53 26 59.5 11.99 17 63.5 9.81 27 63.7 6.38 10"),
    (dict(method="GPTQ", weight_bits="3",protocol="Sequential, asymmetric"), "50.3 15.29 100 58.4 11.41 100 64.0 9.50 100 64.4 6.21 100"),
    (dict(method="QuIP#",weight_bits="2",protocol="Parallel, symmetric"), "44.3 27.05 0 53.4 16.48 0 58.8 13.58 0 61.9 7.27 0"),
    (dict(method="QuIP#",weight_bits="2",protocol="Parallel, denoising"), "45.1 25.51 38 53.9 15.57 84 59.1 12.67 128 61.4 7.19 >100"),
    (dict(method="QuIP#",weight_bits="2",protocol="Sequential, symmetric"), "43.8 26.36 17 53.7 16.29 17 58.0 13.89 −44 60.9 7.39 <0"),
    (dict(method="QuIP#",weight_bits="2",protocol="Sequential, asymmetric"), "45.1 23.04 100 51.3 15.40 100 56.2 12.87 100 60.0 7.26 100"),
], notes="Best configuration by average perplexity. Gap normalized by parallel and sequential asymmetric results within each solver.")
coverage("Table 1, including reported bounds at 13B. Projected quantization time in Figure 2 and supplementary results excluded.")
