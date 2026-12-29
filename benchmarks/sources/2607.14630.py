# Cross-Layer Error Compensation and Finite-Sample Feature-Statistics Matching for Extreme Low-Bit Quantization of Large Language Models
datasets = [dict(benchmark=b,split=x) for b,x in [("WikiText-2","test"),("C4","validation"),("CNN/DailyMail","articles")]]
table(5,"Section 4.1, teacher perplexity",datasets,[(dict(method="FP16 teacher"),"11.951 16.18 14.70")],
      model="Qwen2.5-1.5B",metric="perplexity",direction="lower")
shared = dict(model="Qwen2.5-1.5B",group_size="128",direction="lower",calibration="WikiText-2 training split",
              notes="Ratios use the FP16 teacher. Mean ± SD across three seeds where given. Embedding and LM head remain FP16.")
binary = dict(shared,weight_bits="1",effective_bits="1.125",format="Binary")
table(6,"Table 1",[dict(metric="PPL ratio"),dict(metric="EGE")],[
    (dict(method="(A) RTN (no training)"), ["∼2.2 × 10^9","—"]),
    (dict(method="(B) layer-local reconstruction"), ["∼1.4 × 10^3","—"]),
    (dict(method="(G) logit distillation only"), ["14.09 ± 0.53","1.56 ± 0.07"]),
    (dict(method="(C) statistics matching only"), ["262 ± 47","0.29 ± 0.09"]),
    (dict(method="(D) accumulated error only"), ["9.56 ± 0.15","1.41 ± 0.12"]),
    (dict(method="(E) combination (C)+(D)"), ["11.50 ± 0.20","0.48 ± 0.24"]),
],benchmark="WikiText-2",split="test",**binary)
table(6,"Table 2",[dict(metric="PPL ratio")],[
    (dict(method="(a) nearest rounding"), ["1.201 ± 0.000"]),
    (dict(method="(b) layer-local"), ["1.088 ± 0.003"]),
    (dict(method="(c) statistics only"), ["1.176 ± 0.006"]),
    (dict(method="(d) accumulated error only"), ["1.060 ± 0.002"]),
    (dict(method="(e) combination"), ["1.060 ± 0.003"]),
],benchmark="WikiText-2",split="test",weight_bits="4",effective_bits="4.125",format="INT4",**shared)
table(7,"Table 3",[dict(x,metric=m) for m in ["PPL ratio","EGE"] for x in datasets],[
    (dict(method="(G) distill. only"), ["13.91 ± 0.21","73.8 ± 3.5","54.1 ± 2.0","1.56 ± 0.07","1.70 ± 0.09","2.99 ± 2.05"]),
    (dict(method="(C) stats only"), ["313 ± 114","780 ± 306","484 ± 192","0.29 ± 0.07","0.62 ± 0.28","0.42 ± 0.24"]),
    (dict(method="(D) accum. error"), ["9.62 ± 0.13","46.1 ± 1.4","33.4 ± 0.8","1.41 ± 0.12","1.46 ± 0.16","1.52 ± 0.12"]),
    (dict(method="(E) combination"), ["11.57 ± 0.14","62.9 ± 1.8","44.9 ± 1.1","0.26 ± 0.03","0.53 ± 0.08","0.88 ± 0.15"]),
],**binary)
coverage("All three tables and teacher perplexity from the setup. Individual PPL ratios and statistics discrepancies are retained with reported variation.")
