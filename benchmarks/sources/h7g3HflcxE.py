full=["BAQ","GPTQ","AWQ","SPQR"]
methods=full*2+full[:2]*4+full+full[:2]
models=["Llama2-7B"]*4+["Llama2-13B"]*4+["Llama3-8B"]*2+["OPT-2.7B"]*2+["OPT-6.7B"]*2+["OPT-30B"]*2+["Llama2-7B"]*4+["OPT-6.7B"]*2
cols=[dict(benchmark=b,metric="perplexity",direction="lower") for b in ["C4","WikiText2","PTB"]]+[
    dict(benchmark=b,metric="accuracy",direction="higher") for b in ["SC","PIQA","ARC-E"]]
hw="1 NVIDIA A100 80GB"
table(7,"Table 1",cols,[(dict(method=m,model=a,effective_bits=v.split()[0]),v.split()[1:]) for a,m,v in zip(models,methods,['1.99 430.78 873.39 - 50.03 52.67 27.89',
 '2.00 2.2e3 1.1e4 - 50.03 52.18 25.26',
 '2 2.2e5 1.7e5 - 49.98 52.39 24.75',
 '2.1 1.2e3 3.7e3 2.2e4 49.01 51.74 28.60',
 '2.01 71.45 142.86 1.2e3 53.66 53.75 28.95',
 '2.00 293.79 1.0e3 4.4e3 49.97 51.14 28.25',
 '2 1.2e5 9.5e4 - - 53.26 23.04',
 '2.1 292.97 1.0e3 3.4e3 - - -',
 '1.99 3.7e3 3.2e4 2.1e4 - - -',
 '2.00 2.7e5 1.0e6 1.6e6 - - -',
 '1.92 126.50 282.47 326.53 - 55.17 32.11',
 '2.00 4388 8949 8281 - 48.42 26.94',
 '2.07 33.64 52.71 70.84 - 63.87 43.16',
 '2.00 500.7 2958 2521 - 55.11 31.86',
 '1.95 24.21 31.05 47.98 - 66.97 48.6',
 '2.00 29.59 71.7 88.19 - 66.05 42.47',
 '2.98 10.90 9.26 107.86 72.37 71.98 59.30',
 '3.00 10.39 9.50 7.3e3 71.51 70.78 60.18',
 '3.00 23.85 24.00 - - 65.02 52.78',
 '3.10 9.35 7.68 48.91 73.86 74.37 67.37',
 '3.00 16.78 16.25 22.32 70.92 73.07 60.88',
 '3.00 15.41 15.14 18.46 69.86 73.01 59.47'])],
    calibration="128 random 2048-token C4 segments",hardware=hw,notes="The caption only mentions OPT, while the table also names Llama models.")
table(8,"Table 2",[dict(model=m) for m in ["OPT-2.7B","OPT-6.7B","OPT-13B","OPT-30B"]],
    [(dict(method="GPTQ"),"517.08 1194.45 2423.57 6220.92"),(dict(method="BAQ"),"797.07 1734.22 3336.18 8211.75")],
    metric="running time",unit="s",direction="lower",benchmark="quantization",hardware=hw)
coverage("Tables 1–2 including reported average bit-widths. Figures and inline claims not exhausted.")
