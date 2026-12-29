models=["LLADA-8B","LLADA-1.5-8B","DREAM-7B"]
tasks=["TruthfulQA-MC2","ARC-Challenge","HellaSwag","WinoGrande","PIQA","MMLU","C-EVAL","HumanEval","GSM8K","Avg."]
fp=dict(method="FP",format="FP16",activation_bits="16",weight_bits="16")
quant=dict(method="DLLMQuant",activation_bits="4",weight_bits="4")
methods=[fp]+[dict(quant,method=m) for m in ["RTN","AWQ","DLLMQuant + (AWQ)","QuaRot","DLLMQuant ++ (QuaRot)"]]
table(8,"Table 1",[dict(benchmark=t) for t in tasks],[(dict(methods[i%6],model=models[i//6]),v) for i,v in enumerate(['47.49 44.03 54.06 74.9 74.65 65.85 69.54 32.92 67.48 59.87',
 '40.45 41.83 45.40 64.72 67.95 49.26 57.95 14.02 16.56 44.23',
 '40.87 42.92 46.14 66.88 69.43 51.22 58.43 20.10 36.88 48.09',
 '41.53 43.44 46.51 67.87 70.12 51.72 59.38 22.13 40.66 49.26',
 '42.53 44.20 49.76 69.85 70.75 55.96 56.32 25.33 44.57 51.03',
 '43.53 44.18 51.00 71.85 73.94 57.77 61.22 28.92 56.25 54.29',
 '47.2 88.5 74.7 74.8 74.86 66.0 70.05 49.4 83.3 69.86',
 '39.51 81.77 56.82 65.27 66.91 48.88 58.96 23.44 36.56 53.12',
 '40.96 82.22 66.84 67.93 69.32 51.12 60.03 30.07 57.95 58.49',
 '42.14 83.38 70.09 68.69 70.22 51.63 61.28 32.44 59.55 59.94',
 '43.21 84.23 65.34 69.55 70.17 56.23 57.66 37.33 65.86 61.06',
 '43.87 84.18 69.20 71.74 73.58 57.27 60.04 44.58 74.33 64.31',
 '49.76 59.80 73.30 74.50 75.66 69.5 64.89 57.9 77.2 66.94',
 '41.25 54.34 58.32 64.52 66.26 51.51 49.89 28.90 30.82 49.53',
 '43.66 57.82 65.57 67.13 68.96 55.5 53.27 33.14 48.98 54.89',
 '44.14 58.38 66.93 68.66 69.53 57.63 54.21 35.12 51.14 56.19',
 '47.58 58.18 67.13 70.05 70.36 69.5 53.19 34.48 59.20 58.85',
 '47.86 59.43 70.14 71.54 72.09 69.5 55.89 44.50 66.17 61.90'])],
    metric="reported task score",direction="higher",hardware="NVIDIA A6000")
table(9,"Table 3",[dict(fp,metric="throughput",unit="tokens/s",direction="higher"),dict(quant,metric="throughput",unit="tokens/s",direction="higher"),
    dict(quant,metric="speedup",unit="×",direction="higher"),dict(fp,metric="memory",unit="GB",direction="lower"),
    dict(quant,metric="memory",unit="GB",direction="lower"),dict(quant,metric="memory reduction factor",unit="×",direction="higher")],
    [(dict(model=m),v) for m,v in zip(models,["34.59 50.14 1.71 15.89 4.91 3.24","35.55 60.43 1.70 15.88 4.90 3.24","23.27 35.84 1.54 13.95 4.44 3.14"])],
    hardware="NVIDIA A6000 (default in setup)",benchmark="inference",notes="Reported ratios retained. The LLADA speedup differs from the ratio of its printed throughputs.")
coverage("Tables 1 and 3. Component ablations, plots and inline results remain to check.")
