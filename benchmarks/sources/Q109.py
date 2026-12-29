# SliM-LLM: Salience-Driven Mixed-Precision Quantization for Large Language Models
llama = ["LLaMA-1-7B","LLaMA-1-13B","LLaMA-1-30B","LLaMA-1-65B","LLaMA-2-7B","LLaMA-2-13B","LLaMA-2-70B","LLaMA-3-8B","LLaMA-3-70B"]
wiki = dict(benchmark="WikiText2",metric="perplexity",direction="lower")
def row(method,bits):
    if method.startswith("SliM-LLM"):
        return dict(method=method,weight_bits=bits,calibration="128 random WikiText2 sequences of 2048 tokens",mixed_precision="Group-wise allocation")
    return dict(method=method,weight_bits=bits)
table(7, "Table 1", [dict(model=m) for m in llama], [
    (row("Full precision","16"), "5.68 5.09 4.10 3.53 5.47 4.88 3.31 5.75 2.9"),
    (row("APTQ","3"), "6.76 - - - - - - - -"),
    (row("LLM-MQ","3"), "- - - - - 8.54 - - -"),
    (row("RTN","3"), "7.01 5.88 4.87 4.24 6.66 5.51 3.97 27.91 11.84"),
    (row("AWQ","3"), "6.46 5.51 4.63 3.99 6.24 5.32 - 8.22 4.81"),
    (row("GPTQ","3"), "6.55 5.62 4.80 4.17 6.29 5.42 3.85 8.19 5.22"),
    (row("SliM-LLM","3"), "6.40 5.48 4.61 3.99 6.24 5.26 3.67 7.16 4.08"),
    (row("LLM-MQ","2"), "- - - - - 12.17 - - -"),
    (row("RTN","2"), "1.9e3 781.20 68.04 15.08 4.2e3 122.08 27.27 1.9e3 4.6e5"),
    (row("AWQ","2"), "2.6e5 2.8e5 2.4e5 7.4e4 2.2e5 1.2e5 - 1.7e6 1.7e6"),
    (row("GPTQ","2"), "152.31 20.44 13.01 9.51 60.45 28.14 8.78 210.00 11.90"),
    (row("QuIP","2"), "29.74 12.48 11.57 7.83 39.73 13.48 6.64 84.97 13.03"),
    (row("PB-LLM","2"), "24.61 17.73 12.65 7.85 25.37 49.81 NAN 44.12 11.68"),
    (row("SliM-LLM","2"), "14.58 8.87 7.33 5.90 16.01 9.41 6.28 39.66 9.46"),
], protocol="Statistic quantizer", **wiki)
table(7, "Table 2", [dict(model=m) for m in llama[:7]], [
    (row("Full precision","16"), "5.68 5.09 4.10 3.53 5.47 4.88 3.31"),
    (row("OmniQuant","3"), "6.15 5.44 4.56 3.94 6.03 5.28 3.78"),
    (row("AffineQuant","3"), "6.14 5.45 4.59 - 6.08 5.28 -"),
    (row("SliM-LLM+","3"), "6.07 5.37 4.34 3.72 5.94 5.11 3.35"),
    (row("OmniQuant","2"), "9.72 7.93 7.12 5.95 11.06 8.26 6.55"),
    (row("AffineQuant","2"), "13.51 7.22 6.49 - 10.87 7.64 -"),
    (row("SliM-LLM+","2"), "9.68 7.17 6.41 5.74 10.87 7.59 6.44"),
], protocol="Learnable quantizer", **wiki)
tasks = ["PIQA","ARC-e","ARC-c","BoolQ","HellaSwag","Winogrande"]
table(8, "Table 3", [dict(benchmark=b) for b in tasks+[", ".join(tasks)]], [
    (dict(model="LLaMA-7B", **row("Full precision","16")), "77.47 52.48 41.46 73.08 73.00 67.07 64.09"),
    (dict(model="LLaMA-7B", **row("GPTQ","2")), "55.49 31.02 22.17 53.49 33.84 41.91 39.65"),
    (dict(model="LLaMA-7B", **row("AWQ","2")), "47.78 28.77 21.31 31.19 24.47 40.03 32.26"),
    (dict(model="LLaMA-7B", **row("SliM-LLM","2")), "57.83 33.46 25.09 56.05 36.70 52.64 43.84"),
    (dict(model="LLaMA-7B", **row("OmniQuant","2")), "63.63 43.91 27.32 58.02 48.78 52.97 49.11"),
    (dict(model="LLaMA-7B", **row("SliM-LLM+","2")), "64.96 45.66 28.67 64.59 48.86 53.35 51.02"),
    (dict(model="LLaMA-13B", **row("Full precision","16")), "79.10 59.89 44.45 68.01 76.21 70.31 66.33"),
    (dict(model="LLaMA-13B", **row("GPTQ","2")), "70.37 47.74 35.88 51.57 61.39 60.84 54.63"),
    (dict(model="LLaMA-13B", **row("AWQ","2")), "49.23 30.01 29.49 30.88 26.72 46.30 35.44"),
    (dict(model="LLaMA-13B", **row("SliM-LLM","2")), "73.19 47.95 36.27 55.92 63.04 61.79 56.36"),
    (dict(model="LLaMA-13B", **row("OmniQuant","2")), "73.14 49.38 36.93 63.34 62.19 61.77 57.64"),
    (dict(model="LLaMA-13B", **row("SliM-LLM+","2")), "74.15 50.26 37.04 64.31 63.57 63.11 58.74"),
    (dict(model="LLaMA-30B", **row("Full precision","16")), "80.08 58.92 45.47 68.44 79.21 72.53 67.44"),
    (dict(model="LLaMA-30B", **row("GPTQ","2")), "71.92 48.27 36.20 61.27 65.76 63.11 57.76"),
    (dict(model="LLaMA-30B", **row("AWQ","2")), "49.17 28.56 25.97 34.73 24.97 46.99 35.07"),
    (dict(model="LLaMA-30B", **row("SliM-LLM","2")), "75.52 51.29 39.29 62.01 66.10 64.07 59.71"),
    (dict(model="LLaMA-30B", **row("OmniQuant","2")), "76.23 53.23 39.52 63.34 65.57 64.82 60.22"),
    (dict(model="LLaMA-30B", **row("SliM-LLM+","2")), "76.31 54.07 39.79 63.35 67.14 64.93 60.91"),
    (dict(model="LLaMA-65B", **row("Full precision","16")), "80.79 58.71 46.24 82.29 80.72 77.50 71.04"),
    (dict(model="LLaMA-65B", **row("GPTQ","2")), "76.16 52.48 40.14 77.23 71.96 70.22 64.70"),
    (dict(model="LLaMA-65B", **row("SliM-LLM","2")), "77.09 53.72 40.25 77.51 72.05 70.91 65.26"),
    (dict(model="LLaMA-65B", **row("OmniQuant","2")), "77.78 53.71 40.90 78.04 74.55 68.85 65.64"),
    (dict(model="LLaMA-65B", **row("SliM-LLM+","2")), "78.06 53.90 41.18 78.33 75.59 69.99 66.18"),
], metric="accuracy", shots="0", direction="higher")
table(8, "Table 4", [dict(model="LLaMA-"+s) for s in ["7B","13B","30B","65B"]], [
    (dict(method="ILP"),"17.55 9.51 9.27 7.46"),
    (dict(method="SBA"),"14.58 8.87 7.33 5.90"),
], weight_bits="2", **wiki)
deployment = [
    dict(benchmark="GPU deployment",metric="WM",direction="lower",unit="G"),
    dict(benchmark="GPU deployment",metric="RM",direction="lower",unit="G"),
    dict(benchmark="GPU deployment",metric="perplexity",direction="lower"),
    dict(benchmark="GPU deployment",metric="throughput",direction="higher",unit="tokens/s"),
]
table(8, "Table 5", [dict(model=m,**d) for m in llama[:2] for d in deployment], [
    (row("FP16","16"), "12.6 14.4 5.68 69.2 24.3 27.1 5.09 52.5"),
    (row("GPTQ","3"), "3.2 5.1 6.55 83.4 5.8 8.7 5.62 57.6"),
    (row("SliM-LLM","3"), "3.2 5.2 6.40 79.1 5.8 8.8 5.48 48.5"),
    (row("GPTQ","2"), "2.2 4.4 152.31 83.9 4.0 7.6 20.44 92.6"),
    (row("SliM-LLM","2"), "2.3 4.4 14.58 61.2 4.1 7.8 8.87 73.7"),
], group_size="128", hardware="Nvidia A800")
coverage("All main-body Tables 1–5. Table 1 reproduces PB-LLM NAN. Table 5 follows the two printed model headers and leaves its perplexity corpus unspecified. Figures and appendix tables excluded.")
