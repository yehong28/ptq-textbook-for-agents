# Q322 | GPT3.int8(): 8-bit Matrix Multiplication for Transformers at Scale

table(
    6, "Table 1",
    [
        {"model": "fairseq 125M"},
        {"model": "fairseq 1.3B"},
        {"model": "fairseq 2.7B"},
        {"model": "fairseq 6.7B"},
        {"model": "fairseq 13B"},
    ],
    [
        ({"method": "32-bit Float","format": "32-bit Float"}, "25.65 15.91 14.43 13.30 12.45"),
        ({"method": "Int8 absmax","format": "Int8"}, "87.76 16.55 15.11 14.59 19.08"),
        ({"method": "Int8 zeropoint","format": "Int8"}, "56.66 16.24 14.76 13.49 13.94"),
        ({"method": "Int8 absmax row-wise","format": "Int8"}, "30.93 17.08 15.24 14.13 16.49"),
        ({"method": "Int8 absmax vector-wise","format": "Int8"}, "35.84 16.82 14.98 14.13 16.48"),
        ({"method": "Int8 zeropoint vector-wise","format": "Int8"}, "25.72 15.94 14.36 13.38 13.47"),
        ({"method": "Int8 absmax row-wise + decomposition","format": "Int8"}, "30.76 16.19 14.65 13.25 12.46"),
        ({"method": "Absmax LLM.int8() (vector-wise + decomp)","format": "Int8"}, "25.83 15.93 14.44 13.24 12.45"),
        ({"method": "Zeropoint LLM.int8() (vector-wise + decomp)","format": "Int8"}, "25.69 15.92 14.43 13.24 12.45"),
    ],
    metric="Perplexity",
    direction="lower",
    benchmark="C4",
    split="validation",
    hardware="NVIDIA A40",
)

table(10,"Table 2", [dict(metric="Listed GPU memory",unit="GB")],[
    (dict(method=m,weight_bits=b,model=model,hardware=device+" "+size+" GB",protocol=kind),size)
    for kind,device,size,quant,fp in [
        ("Enterprise","8x A100","80","OPT-175B / BLOOM","OPT-175B / BLOOM"),
        ("Enterprise","8x A100","40","OPT-175B / BLOOM","OPT-66B"),
        ("Academic server","8x RTX 3090","24","OPT-175B / BLOOM","OPT-66B"),
        ("Academic desktop","4x RTX 3090","24","OPT-66B","OPT-30B"),
        ("Paid Cloud","Colab Pro","15","OPT-13B","GPT-J-6B"),
        ("Free Cloud","Colab","12","T0/T5-11B","GPT-2 1.3B"),
    ]
    for m,b,model in [("LLM.int8()","8",quant),("16-bit","16",fp)]
],benchmark="Largest model that can be run",
    notes="Capacity of the listed GPU configuration. Model column gives the authors' largest feasible model label. No peak memory or minimum requirement was measured here.")
coverage("Tables 1 and 2. The manifest uses GPT3.int8(), while the manuscript title uses LLM.int8(). The language-modeling models are the fairseq transformers described on p. 5. Plotted zero-shot results, remaining prose and appendix results are excluded.")
