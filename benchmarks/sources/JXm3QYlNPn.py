models="LLaMA-7b LLaMA-13b LLaMA-7bv2 LLaMA-13bv2 OPT-1.3b OPT-2.7b OPT-6.7b OPT-13b BLOOM-560m BLOOM-1b7 BLOOM-3b BLOOM-7b1".split()
table(7,"Table 3",[dict(method="FP16",format="FP16",weight_bits="16")]+[
    dict(method=m,weight_bits="4",format="Uniform per-row asymmetric",mixed_precision="Transformer block linear layers",
        calibration="pile-10k" if m!="RTN" else None) for m in ["RTN","GPTQ","GPTQ-R","Ours","Ours-v2"]],
    [(dict(model=m),v) for m,v in zip(models,['7.34 8.12 8.64 7.82 7.84 7.67',
 '6.80 7.23 7.13 7.10 7.05 6.95',
 '7.26 8.16 7.90 7.83 11.20 9.89',
 '6.73 7.14 6.87 7.06 7.72 6.91',
 '16.07 27.49 17.04 16.84 16.92 16.63',
 '14.34 18.83 15.06 14.95 14.97 14.70',
 '12.71 14.37 13.39 13.05 13.08 12.92',
 '12.06 13.32 12.29 12.27 12.48 12.32',
 '26.59 29.87 28.15 - 28.12 27.69',
 '19.49 21.25 20.71 - 20.41 20.14',
 '17.48 18.76 18.18 - 18.18 17.95',
 '15.20 16.05 15.67 - 15.67 15.53'])],metric="perplexity",direction="lower",benchmark="C4",
    notes="GPTQ-R includes act-order, absent for BLOOM. Ours-v2 adds minmax tuning.")
coverage("Table 3, W4 C4 perplexity. Task results and other comparisons still pending.")
