# SKIM: Any-bit Quantization Pushing The Limits of Post-Training Quantization
ppl = dict(metric="perplexity", direction="lower")
corpora = [dict(benchmark=b) for b in ["WikiText2","C4"]]
def panels(rows):
    output = []
    for method,line in rows:
        data = line.split()
        for j,panel in enumerate(["4 bit","3.x bit","3 bit","2.x bit"]):
            b,w,c = data[3*j:3*j+3]
            if w==c=="-":
                continue
            config = dict(method=method,protocol=panel+" comparison")
            if "." in b:
                config["effective_bits"]=b
            else:
                config["weight_bits"]="16" if method=="FP16" else b
            if method=="SqueezeLLM" and j==3:
                config["notes"]="Reproduced with merged implementation"
            output.append((config,[w,c]))
    return output
table(7, "Table 1", corpora, panels([
    ("FP16","- 5.68 7.08 - 5.68 7.08 - 5.68 7.08 - 5.68 7.08"),
    ("SqueezeLLM","4 5.79 7.21 3.24 6.13 7.56 3 6.32 7.75 2.23 11.32 15.69"),
    ("OmniQuant","4 5.86 7.34 3.24 6.15 7.75 3 6.48 8.19 2.25 9.72 12.79"),
    ("QuIP#","4 5.83 7.25 - - - 3 6.29 7.82 2 9.95 11.70"),
    ("SKIM","4 5.79 7.20 3.2 6.07 7.52 3 6.21 7.68 2.25 8.99 11.00"),
]), model="LLaMA-7B", **ppl)
table(7, "Table 1", corpora, panels([
    ("FP16","- 5.47 6.97 - 5.47 6.97 - 5.47 6.97 - 5.47 6.97"),
    ("SqueezeLLM","4 5.62 7.12 3.24 5.96 7.51 3 6.18 7.72 2.23 - -"),
    ("OmniQuant","4 5.74 7.35 3.25 6.03 7.75 3 6.58 8.65 2.25 11.06 15.02"),
    ("QuIP#","4 5.66 7.17 - - - 3 6.19 7.85 2 12.30 14.80"),
    ("SKIM","4 5.60 7.11 3.2 5.91 7.48 3 6.09 7.66 2.25 10.10 12.42"),
]), model="LLaMA2-7B", **ppl)
table(7, "Table 2", [dict(protocol=p) for p in ["Weighted K-means","Scaling vector"]], [
    (dict(method="L-full"), "- 6.24"),
    (dict(method="S-diag"), "6.33 6.27"),
    (dict(method="L-diag"), "6.36 6.29"),
], model=None, benchmark=None, notes="Table 2 does not name model or corpus", weight_bits="3", **ppl)
tasks = ["PIQA","ARC-C","ARC-E","MMLU"]
table(8, "Table 3", [dict(benchmark=b) for b in tasks+[", ".join(tasks)]], [
    (dict(method="Original",weight_bits="16"), "77.0 42.1 64.5 45.9 57.4"),
    (dict(method="SqueezeLLM",weight_bits="3"), "75.6 38.8 61.1 41.3 54.2"),
    (dict(method="SKIM",weight_bits="3"), "76.1 40.6 61.3 42.3 55.1"),
    (dict(method="SqueezeLLM",weight_bits="4"), "77.0 41.8 63.8 45.1 56.9"),
    (dict(method="SKIM",weight_bits="4"), "76.9 42.5 64.6 45.4 57.3"),
], model="LLaMA2-7B", metric="accuracy", direction="higher", unit="%")
table(8, "Table 4", [dict(model=m) for m in ["LLaMA-7B","LLaMA-13B"]], [
    (dict(method="FP16",weight_bits="16"), "12.72 24.63"),
    (dict(method="Squeeze",weight_bits="3"), "3.01 5.45"),
    (dict(method="Squeeze",protocol="3.x bit"), "3.26 5.88"),
    (dict(method="SKIM",weight_bits="3"), "2.98 5.41"),
    (dict(method="SKIM",protocol="3.x bit"), "3.13 5.69"),
], benchmark="64-token generation", metric="peak memory", unit="GB", direction="lower")
coverage("All four main-body tables. Model names use table headings where the prose disagrees. Empty Table 1 cells omitted. Table 2 leaves model and corpus unspecified. Table 4 labels its fractional panel 3.x. Figures and supplementary evaluations excluded.")
