table(9,"Table 1",[dict(method="Standard"),dict(method="RSR")],[
    (dict(model="Llama3-8B-1.58bit"),"392±20 225±29"),
    (dict(model="Falcon3-3B-1.58bit"),"560±24 206±21"),
    (dict(model="Falcon3-10B-1.58bit"),"364±82 210±24")],
    weight_bits="1.58",benchmark="GPU inference",metric="average inference time",direction="lower",unit="µs",
    hardware="NVIDIA Tesla T4",protocol="Mean ± standard deviation",notes="PyTorch standard implementation. Token workload and timing procedure unverified.")
coverage("Main Table 1. Kernel microbenchmarks and narrative results pending.")
