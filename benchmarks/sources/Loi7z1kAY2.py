# DRQ. Secondary text extraction resolves the reading order in the first table.
columns=[]
tasks="PIQA HellaSwag MMLU BoolQ ARC-C ARC-E WinoGrande Mean".split()
metrics=[dict(benchmark=b,metric="perplexity",direction="lower") for b in ("WikiText-2","C4")]
metrics.extend(dict(benchmark=b,metric="accuracy",shots="0",unit="%",direction="higher") for b in tasks)
for model in ["Llama-3.2-1B","Llama-3.2-3B","Llama-3.1-8B","Llama-3.1-70B"]:
    columns.extend(dict(m,model=model) for m in metrics[:2]+[dict(metrics[-1],benchmark="Seven-task mean")])
rows=[]
for i,(method,s) in enumerate([('Unquantized', '13.16 20.82 58.68 11.05 16.19 66.48 7.22 11.24 74.40 3.78 8.24 80.64'),
 ('GPTQ', '1719.88 1.03e4 34.75 141.54 645.35 34.58 139.90 681.48 35.49 13.92 31.77 48.23'),
 ('+ DRQ', '1402.87 7233.14 35.93 130.02 585.86 35.03 98.67 390.36 36.64 12.48 27.11 54.56'),
 ('AWQ', '1.08e5 1.22e5 35.39 2.42e5 5.57e5 35.38 1.63e6 1.84e6 37.80 1.42e6 1.25e6 37.99'),
 ('+ DRQ', '1.31e4 1.80e4 36.51 1.85e4 1.03e5 38.38 7.76e5 5.66e5 38.01 1.31e6 1.17e6 38.01'),
 ('GPTQ', '18.65 28.84 50.50 15.74 30.34 55.83 8.60 15.39 68.46 5.41 10.01 78.67'),
 ('+ DRQ', '17.64 28.42 51.68 14.63 22.11 60.24 8.61 14.91 69.48 5.39 9.92 79.03'),
 ('AWQ', '21.12 32.73 52.65 15.19 20.80 61.69 9.01 14.43 69.90 5.38 9.77 79.02'),
 ('+ DRQ', '20.89 31.82 53.08 14.90 20.52 62.54 9.00 14.43 70.10 5.37 9.77 79.23'),
 ('GPTQ', '14.27 22.24 57.47 11.96 17.57 65.26 7.48 12.07 73.11 4.17 8.59 80.22'),
 ('+ DRQ', '14.21 22.12 58.13 11.64 17.17 65.96 7.46 12.02 74.00 4.14 8.57 80.55'),
 ('AWQ', '14.55 22.63 57.27 11.56 16.89 66.18 7.55 12.03 73.49 4.18 8.62 80.38'),
 ('+ DRQ', '14.41 22.54 57.43 11.52 16.81 66.70 7.55 12.02 73.62 4.19 8.61 80.52')]):
    if method=="+ DRQ":
        method=rows[-1][0]["method"]+" + DRQ"
    c=dict(method=method,weight_bits=None if i==0 else str(2+(i-1)//4))
    rows.append((c,s))
table(7,"Table 1",columns,rows)
table(7,"Table 2",metrics,[(dict(method="GPTQ"),"9.29 15.01 78.24 75.85 72.16 86.15 49.57 73.99 68.90 72.12"),
    (dict(method="GPTQ + DRQ"),"9.20 14.90 78.78 76.00 73.07 85.87 52.99 76.05 67.56 72.90")],model="Qwen3-30B-A3B",weight_bits="3",activation_bits="16")
coverage("Tables 1 and 2. Cross-checked row order using a second text extraction of the ICLR manuscript. Additional prose and figures remain unchecked.")
