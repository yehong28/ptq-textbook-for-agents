# ZeroQuant-V2. Never assign a best-of-methods result to an individual algorithm.
models=["OPT-6.7b","OPT-13b","OPT-30b","OPT-66b","BLOOM-1.7b","BLOOM-3b","BLOOM-7.1b","BLOOM-176b"]
cols=[dict(model=m) for m in models]
ppl=dict(benchmark="Wikitext-2, PTB, C4",metric="average perplexity",direction="lower",split="validation",shots="0")
base=dict(method="W16A16",weight_bits="16",activation_bits="16")
def cfg(method,w,a,fmt="asymmetric"):
    return dict(method=method,weight_bits=w,activation_bits=a,format=fmt)
comparison=[base]+[cfg(name,w,a,fmt) for name,w,a,fmt in [
    ("W8sym-A16","8","16","symmetric weights"),("W8asym-A16","8","16","asymmetric weights"),
    ("W4sym-A16","4","16","symmetric weights"),("W4asym-A16","4","16","asymmetric weights"),
    ("W16-A8sym","16","8","symmetric activations"),("W16-A8asym","16","8","asymmetric activations")]]
table(4,"Table 2",cols,list(zip(comparison,['11.90 11.22 10.70 10.33 20.43 17.58 14.96 10.90',
 '11.90 11.22 10.70 10.33 20.43 17.59 14.97 10.90',
 '11.90 11.22 10.70 10.33 20.45 17.59 14.97 10.90',
 '14.36 12.73 11.77 97.05 23.18 19.36 16.27 11.28',
 '13.44 12.09 11.52 31.52 22.47 19.01 15.90 11.20',
 '26.04 3171.49 2048.21 2638.09 20.68 17.73 15.28 12.10',
 '12.62 15.36 23.57 561.35 20.52 17.65 15.14 11.62'])),**ppl)
variants=[base]+[cfg(m,"4",a) for a in ("16","8") for m in ("RTN","GPTQ","ZQ-Local∗","ZQ-Global∗")]
table(6,"Table 3",cols,list(zip(variants,['11.90 11.22 10.70 10.33 20.43 17.58 14.96 10.90',
 '13.44 12.09 11.52 31.52 22.47 19.01 15.90 11.20',
 '12.28 11.42 10.78 10.52 21.58 18.33 15.50 11.02',
 '12.46 11.64 11.05 10.79 21.70 18.50 15.55 11.11',
 '12.38 11.62 11.04 10.68 21.38 18.33 15.52 11.05',
 '14.80 26.36 86.26 815.00 22.75 19.17 16.19 12.22',
 '13.88 17.28 20.71 648.69 21.71 18.44 15.75 11.86',
 '13.24 14.23 18.53 16.32 21.86 18.66 15.75 11.19',
 '13.17 13.07 14.65 37.82 21.43 18.39 15.58 11.49'])),notes="Stars denote the tuned ZQ settings.",**ppl)
variants=[base]+[dict(cfg("Best optimization-based method","4","16"),group_size=g) for g in ["Per-row","1024","512","256","128","32"]]
table(7,"Table 4",cols,list(zip(variants,['11.90 11.22 10.70 10.33 20.43 17.58 14.96 10.90',
 '12.28 11.42 10.78 10.52 21.38 18.33 15.50 11.02',
 '12.16 11.36 10.75 10.52 31.03 N/A 15.24 10.96',
 '12.08 11.32 10.73 10.52 20.93 17.99 15.20 10.95',
 '12.05 11.28 10.74 10.50 20.95 17.97 15.18 10.95',
 '12.10 11.28 10.74 10.44 20.92 17.90 15.17 10.94',
 '12.03 11.28 10.72 10.41 20.82 17.88 15.16 10.95'])),notes="Best result by configuration. N/A is an incompatible block size.",**ppl)
variants=[dict(cfg("Best of GPTQ, ZQ-Local and ZQ-Global","4",a),group_size=g) for a,g in [
    ("16","W128"),("8","W per-row, A per-row"),("8","W per-row, A128"),("8","W128, A128")]]
table(7,"Table 5",cols,list(zip(variants,['12.10 11.28 10.74 10.44 20.92 17.90 15.17 10.94',
 '13.17 13.07 14.65 16.32 21.43 18.39 15.58 11.19',
 '12.29 11.45 10.80 10.61 21.59 18.31 15.52 11.03',
 '12.04 11.31 10.75 10.45 21.27 17.86 15.19 10.96'])),**ppl)
table(8,"Table 6",[dict(group_size="W128, A"+g) for g in ["1024","512","256","128","32"]],
      [(cfg("W4A8 block size sweep","4","8","asymmetric weights"),['10.98 10.97 10.95 10.95 10.95'][0])],model="BLOOM-176B",**ppl)
variants=[cfg("W8A16","8","16",None)]
for b in ["4","3","2"]:
    variants.extend([cfg("GPTQ",b,"16"),dict(cfg("GPTQ + LoRC",b,"16"),mixed_precision="INT8 low-rank factors, m=8")])
table(9,"Table 7",[dict(model=m,group_size=g) for g in ("per-row","256") for m in models[:4]+models[-1:]],
      list(zip(variants,['11.90 11.22 10.70 10.33 10.90 11.90 11.22 10.70 10.33 10.90',
 '12.28 11.42 10.78 10.78 11.02 12.05 11.28 10.74 10.50 10.95',
 '12.10 11.36 10.76 10.34 10.98 11.99 11.29 10.70 10.29 10.93',
 '14.18 12.43 11.28 17.77 49.46 12.79 11.63 10.9 11.34 11.13',
 '13.00 11.90 11.14 10.63 11.30 12.40 11.57 10.83 10.42 11.08',
 '120.56 40.17 25.74 225.45 Explode 23.13 15.55 12.68 308.49 12.64',
 '24.17 18.53 14.39 13.01 14.15 16.27 14.30 12.37 11.54 12.21'])),notes="The uncorrected OPT-66b W4 per-row value is 10.78 here. Table 3 gives 10.52 for GPTQ.",**ppl)
table(9,"Table 8",[dict(model=m,protocol=g) for g,n in [("coarse",4),("fine",3)] for m in models[:n]],
      [(dict(mixed_precision=f+" low-rank factors"),s) for f,s in zip(["FP16","INT8"],['12.08 11.35 10.76 10.31 11.993 11.290 10.703', '12.10 11.36 10.76 10.34 11.987 11.290 10.700'])],**cfg("GPTQ + LoRC","4","16"),**ppl)
table(10,"Table 9",[dict(model=m) for m in ["OPT-1.3b","OPT-6.7b","OPT-30b"]],
      [(dict(method="baseline" if m=="0" else "LoRC",protocol="m = "+m),s) for m,s in zip(["0","1","4","8","16","32"],['15.95 12.06 10.73', '15.93 12.01 10.73', '15.73 12.00 10.72', '15.76 11.99 10.70', '15.74 12.00 10.69', '15.71 12.01 10.69'])],
      weight_bits="4",activation_bits="16",**ppl)
coverage("Tables 2–9. Table 1 defines thresholds. Preserves aggregate PPL without allocating it to individual datasets. The figures, narrative and appendices are outside this extraction.")
