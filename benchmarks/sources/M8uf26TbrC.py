models=["OPT-2.7B","OPT-6.7B","LLaMA2-7B","LLaMA2-13B"]
def method(name,w):
    return dict(method=name,effective_bits=w,mixed_precision="Channel-wise" if name=="CMPQ" else None)
rows=[(dict(method="FP16",weight_bits="16",format="FP16"),"12.47 13.17 10.86 11.74 5.47 6.97 4.88 6.47")]
for w,g in zip("234",[['>100 >100 >100 >100 >100 >100 >100 >100',
  '>100 >100 >100 >100 36.77 35.7 13.67 16.45',
  '– – – – >100 >100 >100 >100',
  '>100 38.07 22.33 21.62 27.12 31.33 10.09 13.13',
  '>100 >100 >100 >100 96.61 85.16 15.69 17.02',
  '32.46 28.32 18.63 18.31 14.37 15.97 9.14 11.25'],
 ['>100 >100 >100 >100 >100 >100 10.68 12.50',
  '17.09 18.14 14.87 17.13 6.25 7.97 6.17 7.06',
  '16.32 16.28 11.41 12.30 6.24 7.84 5.32 6.94',
  '17.44 15.63 11.51 13.30 6.80 7.75 5.65 7.25',
  '18.09 17.42 16.01 16.51 7.16 8.94 5.89 7.64',
  '13.38 14.05 11.45 12.26 6.14 7.66 5.34 6.93'],
 ['16.69 18.75 12.15 14.40 6.12 7.72 5.20 6.83',
  '12.93 14.99 11.49 13.16 5.72 7.23 5.08 6.74',
  '12.73 13.48 10.93 11.86 5.72 7.13 4.98 6.56',
  '12.69 14.55 10.98 12.86 5.72 6.69 5.29 6.83',
  '13.06 13.70 11.04 12.22 5.68 7.22 4.98 6.58',
  '12.63 13.33 10.95 11.83 5.61 7.10 4.98 6.55']]):
    rows.extend((method(m,w),v) for m,v in zip("RTN GPTQ AWQ QuIP LLM-MQ CMPQ".split(),g))
table(8,"Table 2",[dict(benchmark=b,model=m) for m in models for b in ["WikiText-2","C4"]],rows,metric="perplexity",direction="lower",hardware="2 A6000 GPUs")
table(9,"Table 3",[dict(model=m) for m in models],[(method(m,w),v) for m,w,v in [
    ("SqueezeLLM","2","– – 10.79 7.91"),("CMPQ","2","32.46 18.63 14.37 9.14"),("CMPQ","2.2","22.03 16.23 9.32 7.33"),
    ("SqueezeLLM","3","13.43 11.31 5.96 5.23"),("CMPQ","3","13.38 11.45 6.14 5.34"),("CMPQ","3.2","13.12 11.29 5.95 5.21"),
    ("SqueezeLLM","4","12.60 10.92 5.57 4.96"),("CMPQ","4","12.63 10.95 5.61 4.98")]],metric="perplexity",direction="lower",benchmark="WikiText-2")
table(9,"Table 3",[dict(model=m) for m in models],[(dict(metric="model size"),"4.94 12.40 12.37 24.02"),
    (dict(metric="memory for backpropagation"),"19.76 49.61 49.48 96.07")],benchmark="memory",method=None,direction="lower",unit="GB",protocol="Batch 1",
    notes="One memory pair per model, no method-specific label.")
coverage("Tables 2 and 3. The preliminary and calibration comparisons, plots and inline claims remain to check.")
