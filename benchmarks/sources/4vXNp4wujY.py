# AMS-Quant, §4.1
formats=["FP16","FP6 (e2m3)","FP5.3 (e2m3)","FP5 (e2m2)","FP4.5 (e2m2)","FP4.3 (e2m2)","FP4.25 (e2m2)","FP4 (e2m1)"]
rows=[]
for model,block in zip(["Qwen3-4B-Instruct-2507","Qwen2.5-7B-Instruct","Llama-3.2-3B-Instruct","Llama-3.1-8B-Instruct"],[['80.96 89.69 72.45 81.03',
  '79.85 89.76 72.17 80.59',
  '81.70 88.86 71.74 80.77',
  '81.52 88.02 70.18 79.91',
  '80.04 88.70 71.49 80.08',
  '78.19 89.76 70.79 79.58',
  '79.30 88.32 70.30 79.31',
  '77.82 84.31 67.72 76.62'],
 ['71.72 80.97 71.77 74.82',
  '72.09 81.43 71.55 75.02',
  '72.27 80.36 71.97 74.87',
  '70.79 82.18 71.39 74.79',
  '72.46 80.06 70.68 74.40',
  '73.20 80.82 70.86 74.96',
  '71.72 80.59 70.81 74.37',
  '71.53 77.48 69.02 72.68'],
 ['68.21 77.41 61.73 69.12',
  '69.32 77.10 61.24 69.22',
  '70.43 76.88 61.82 69.71',
  '67.65 75.89 60.96 68.17',
  '71.72 74.83 59.76 68.77',
  '68.58 73.92 59.38 67.29',
  '69.13 73.09 59.16 67.13',
  '65.25 69.22 56.74 63.74'],
 ['73.57 84.15 68.93 75.55',
  '74.12 84.15 68.88 75.72',
  '74.86 84.46 68.53 75.95',
  '73.94 81.88 68.19 74.67',
  '75.60 81.73 67.51 74.95',
  '74.49 81.12 66.80 74.14',
  '73.75 81.27 66.97 74.00',
  '70.24 76.80 65.04 70.69']]):
    for i,(fmt,v) in enumerate(zip(formats,block)):
        rows.append((dict(model=model,format=fmt,method="AMS-Quant" if i in (2,4,5,6) else "FP16" if i==0 else "RTN",
                          effective_bits=fmt.split()[0][2:]),v))
table(8,"Table 2",[
    dict(benchmark="IFEval",benchmark_version="IFEval gen 3321a3",metric="Prompt-level-strict-accuracy"),
    dict(benchmark="GSM8k",benchmark_version="gsm8k gen 17d0dc",metric="Accuracy"),
    dict(benchmark="MMLU",benchmark_version="mmlu gen 23a9a9",metric="Accuracy"),
    dict(benchmark="Avg.",metric="Mean of the three reported metrics")
],rows,direction="higher",evaluator="OpenCompass",notes="Format labels supply the nominal bit rates. Task identifiers follow p. 7.")
coverage("Table 2 on p. 8 for all formats and models. Figure-based efficiency results and the earlier format comparison are not transcribed.")
