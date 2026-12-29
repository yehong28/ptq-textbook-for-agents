# Outlier-Aware Post-Training Quantization for Discrete Graph Diffusion Models
table(7,"Table 1",[dict(benchmark=b,metric="Peak inference memory",unit="GB") for b in ["QM9","MOSES"]],[
    (dict(method="baseline",format="FP32"), "6.4 8.7"),
    (dict(method="baseline",format="BF16"), "3.4 4.6"),
    (dict(method="RTN",format="W4A4"), "1.6 2.3"),
    (dict(method="GPTQ",format="W4A4"), "1.6 2.3"),
    (dict(method="SVDQuant",format="W4A4"), "2.0 3.0"),
    (dict(method="DuQuant",format="W4A4"), "2.1 3.2"),
    (dict(method="SqueezeLLM",format="W4A16"), "2.3 3.6"),
    (dict(method="Bit-DGDM",format="W4A4"), "2.3 3.8"),
],model="Digress",direction="lower")
coverage("Table 1 peak inference memory only. Excludes generation quality, speeds and protein tasks.")
