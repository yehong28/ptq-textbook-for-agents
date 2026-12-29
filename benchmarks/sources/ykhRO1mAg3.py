table(6,"Table 3",[dict(method="Original",weight_bits="16",activation_bits="16",format="FP16",calibration=None),
    dict(method="SmoothQuant",weight_bits="8",activation_bits="8"),dict(method="SmoothQuant",weight_bits="4",activation_bits="8"),
    dict(method="FPTQ",weight_bits="4",activation_bits="8")],[(dict(model=m),s) for m,s in [('BLOOM-7B1', '57.9080% 59.6352% 58.0245% 58.2185%'),
 ('LLaMA-7B', '73.7435% 73.7823% 64.1762% 73.8017%'),
 ('LLaMA-13B', '76.1886% 76.3633% 69.9010% 75.7423%'),
 ('LLaMA-65B', '79.1966% 78.6920% 69.9787% 79.1384%'),
 ('LLaMA-2-7B', '73.7046% 74.1510% 55.5987% 72.4820%'),
 ('LLaMA-2-13B', '76.6350% 75.5288% 69.7652% 75.3154%'),
 ('LLaMA-2-70B', '79.5653% 78.7891% 76.5185% 78.7114%')]],
    benchmark="LAMBADA",metric="accuracy",unit="%",direction="higher",calibration="512 random samples from the Pile")
coverage("Table 3, including the two different SmoothQuant settings. The MMLU, commonsense and LLM-QAT comparisons remain to check.")
