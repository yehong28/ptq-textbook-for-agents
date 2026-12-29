# Perplexity results from the toolbox experiment.
rows=[(dict(method="Baseline",weight_bits="16",activation_bits="16"),"5.47 37.92 7.22")]
for w,pair in zip("843",[["19.70 3026.75 11.27","21.18 3110.05 11.27"],
    ["34.87 5133.82 20.82","22.95 1359.59 13.39"],["24041.06 42625.86 29585.39","290.77 - 231.02"]]):
    rows.extend((dict(method=m,weight_bits=w,activation_bits="8",group_size="128",
        calibration="128 random 512-token segments from C4"),scores) for m,scores in zip(["SmoothQuant","SmoothQuant+GPTQ"],pair))
table(9,"Table 5",[dict(benchmark=b) for b in ["WikiText-2","C4","PTB"]],rows,
    model="LLaMA-2-7B",metric="perplexity",direction="lower",
    notes="The prose claims a consistent improvement. Several W8A8 values are worse with GPTQ, and the combined W3A8 C4 value is missing.")
coverage("Table 5 only. Multi-dataset generalization tables have interleaved columns in the archived text and need a layout check.")
