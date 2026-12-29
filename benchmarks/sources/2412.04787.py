# Direct quantized training, §4, Table 1
metrics=[dict(benchmark="WikiText-2",split="test",metric="perplexity",direction="lower")]
metrics.extend(dict(benchmark=b,shots="0",metric="accuracy",direction="higher") for b in ["WinoGrande","ARC (easy)","ARC (challenge)","PIQA","SciQ"])
recipes=[dict(method="FP32",format="FP32",weight_bits="32"),dict(method="BitNet b1.58",format="ternary weights",weight_bits="1.58"),
         dict(method="DQT 8 bit",weight_bits="8"),dict(method="DQT 8 bit (ternary Inf.)",format="ternary weights at inference",notes="Trained with 8-bit weights. Nominal inference bit count unspecified.")]
for dataset,values in [("Wikipedia",["27.03 49.01 39.56 23.29 56.20 70.70","34.90 51.38 36.74 22.95 54.68 69.40","30.94 49.96 37.54 23.55 56.47 69.50","35.51 51.30 36.36 24.23 54.19 68.90"]),
                       ("FineWeb",["19.99 52.33 48.06 25.00 67.90 80.20","28.20 51.22 44.36 22.53 65.40 75.40","25.43 51.97 45.12 23.63 66.38 75.90","27.32 51.70 45.62 22.87 65.51 75.70"])]:
    table(10,"Table 1",metrics,list(zip(recipes,values)),model="1B",training=dataset,protocol="sequence length 512")
coverage("Table 1, both training corpora, zero-shot tasks and test perplexity. Curves of memory and loss were not digitized.")
