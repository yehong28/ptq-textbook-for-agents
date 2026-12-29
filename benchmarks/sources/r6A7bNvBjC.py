models=["Gemma 2 2B","Gemma 2 9B"]
shared=dict(benchmark="Gemma 2 benchmarks",metric="average score",direction="higher")
table(9,"Table 3",[dict(model=m) for m in models],[(dict(method="Unquantized"),"48.0 63.9")],**shared)
table(9,"Table 3",[dict(model=m,weight_bits=w,group_size=g,format="per-channel" if not g else "subchannel")
    for m in models for w in "34" for g in [None,"256","128"]],[
    (dict(method="uniform"),"23.3 33.1 34.9 41.3 44.7 45.4 28.0 50.4 58.0 58.1 61.1 62.3"),
    (dict(method="random"),"26.1 34.0 35.3 43.6 44.5 45.3 40.4 52.0 59.0 60.3 61.9 62.3"),
    (dict(method="CafeQ"),"35.1 38.7 39.1 45.3 45.8 45.9 53.7 60.6 61.7 61.9 62.4 62.4")],
    mixed_precision="Embeddings and activations left unquantized",notes="N/A group size denotes per-channel quantization. Individual benchmarks given in appendix.",**shared)
coverage("Table 3. Blocks by model, then bit width, then per-channel, 256 and 128. Limited to the reported aggregate. Component and size ablations pending.")
