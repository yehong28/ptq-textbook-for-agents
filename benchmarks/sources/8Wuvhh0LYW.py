# ICLR 2024 OmniQuant. Tables 1 and 2 retain published averages, even when unusual.
def method(name,bits,act,group=None):
    d=dict(method=name,weight_bits=bits,activation_bits=act,group_size=group)
    if name=="FP16":
        d.update(format="FP16")
    if name=="OmniQuant":
        d.update(calibration="128 random WikiText2 segments, 2048 tokens",training="AdamW batch 1, "+("40" if bits=="2" else "20")+" epochs")
        if act!="16":
            d.update(mixed_precision="Softmax output kept in full precision")
    if act!="16" and name in ("OmniQuant","SmoothQuant","OS+"):
        d.update(format="INT"+bits,protocol="Per-channel weights and per-token activations")
    return d
columns=[method("FP16","16","16")]
for bits,group in [("2",None),("2","128"),("2","64"),("3",None),("3","128"),("4",None),("4","128")]:
    for m in ["RTN","GPTQ","AWQ","OmniQuant"]:
        if not (bits=="2" and group is None and m=="AWQ"):
            columns.append(method(m,bits,"16",group))
values=[('1-7B',
  '5.68 1.1e5 2.1e3 15.47 1.9e3 44.01 2.6e5 9.72 188.32 22.10 2.5e5 8.90 25.73 8.06 11.88 6.49 7.01 6.55 6.46 6.15 6.43 6.13 '
  '6.08 5.86 5.96 5.85 5.81 5.77'),
 ('1-13B',
  '5.09 6.8e4 5.5e3 13.21 781.20 15.60 2.8e5 7.93 101.87 10.06 2.7e5 7.34 11.39 6.76 7.45 5.68 5.88 5.62 5.51 5.44 5.55 5.40 '
  '5.34 5.21 5.25 5.20 5.20 5.17'),
 ('1-30B',
  '4.10 2.4e4 499.75 8.71 68.04 10.92 2.4e5 7.12 19.20 8.54 2.3e5 6.59 14.95 5.84 10.07 4.74 4.87 4.80 4.63 4.56 4.57 4.48 4.39 '
  '4.25 4.23 4.23 4.21 4.19'),
 ('1-65B',
  '3.53 2.2e4 55.91 7.58 15.08 9.51 7.4e4 5.95 9.39 8.31 7.4e4 5.65 10.68 5.06 5.21 4.04 4.24 4.17 3.99 3.94 3.87 3.83 3.76 3.71 '
  '3.67 3.65 3.62 3.62'),
 ('2-7B',
  '5.47 3.8e4 7.7e3 37.37 4.2e3 36.77 2.2e5 11.06 431.97 20.85 2.1e5 9.62 539.48 8.37 24.00 6.58 6.66 6.29 6.24 6.03 6.11 5.83 '
  '6.15 5.74 5.72 5.61 5.62 5.58'),
 ('2-13B',
  '4.88 5.6e4 2.1e3 17.21 122.08 28.14 1.2e5 8.26 26.22 22.44 1.2e5 7.56 10.68 6.44 10.45 5.58 5.51 5.42 5.32 5.28 5.20 5.13 '
  '5.12 5.02 4.98 4.98 4.97 4.95'),
 ('2-70B',
  '3.31 2.0e4 77.95 7.81 27.27 NAN - 6.55 10.31 NAN - 6.11 7.52 4.82 - 3.92 3.97 3.85 - 3.78 3.67 3.58 - 3.47 3.46 3.42 - 3.40')]
table(7,"Table 1",columns,[(dict(model="LLaMA-"+m),v) for m,v in values],benchmark="WikiText2",metric="perplexity",direction="lower")
rows=[]
for i,(recipe,values) in enumerate([('FP16 -', '77.47 52.48 41.46 73.08 73.00 67.07 64.09'),
 ('W6A6 SmoothQuant', '76.75 51.64 39.88 71.75 71.67 65.03 62.81'),
 ('W6A6 OS+', '76.82 51.35 41.13 72.08 71.42 65.98 61.13'),
 ('W6A6 OmniQuant', '77.09 51.89 40.87 72.53 71.61 65.03 63.17'),
 ('W4A4 SmoothQuant', '49.80 30.40 25.80 49.10 27.40 48.00 38.41'),
 ('W4A4 LLM-QAT', '51.50 27.90 23.90 61.30 31.10 51.90 41.27'),
 ('W4A4 LLM-QAT+SQ', '55.90 35.50 26.40 62.40 47.80 50.60 46.43'),
 ('W4A4 OS+', '62.73 39.98 30.29 60.21 44.39 52.96 48.43'),
 ('W4A4 OmniQuant', '66.15 45.20 31.14 63.51 56.44 53.43 52.65'),
 ('FP16 -', '79.10 59.89 44.45 68.01 76.21 70.31 66.33'),
 ('W6A6 SmoothQuant', '77.91 56.60 42.40 64.95 75.36 69.36 64.43'),
 ('W6A6 OS+', '78.29 56.90 43.09 66.98 75.09 69.22 64.92'),
 ('W6A6 OmniQuant', '78.40 57.28 42.91 67.00 75.82 68.27 64.95'),
 ('W4A4 SmoothQuant', '61.04 39.18 30.80 61.80 52.29 51.06 49.36'),
 ('W4A4 OS+', '63.00 40.32 30.38 60.34 53.61 51.54 49.86'),
 ('W4A4 OmniQuant', '69.69 47.39 33.10 62.84 58.96 55.80 54.37'),
 ('FP16 -', '80.08 58.92 45.47 68.44 79.21 72.53 67.44'),
 ('W6A6 SmoothQuant', '77.14 57.61 42.91 65.56 78.07 69.92 65.20'),
 ('W6A6 OS+', '80.14 58.92 45.05 68.02 77.96 71.98 67.01'),
 ('W6A6 OmniQuant', '79.81 58.79 45.22 68.38 78.95 72.21 67.23'),
 ('W4A4 SmoothQuant', '58.65 35.53 27.73 60.42 35.56 48.06 44.83'),
 ('W4A4 OS+', '67.63 46.17 34.40 60.70 54.32 52.64 52.62'),
 ('W4A4 OmniQuant', '71.21 49.45 34.47 65.33 64.65 59.19 56.63'),
 ('FP16 -', '80.79 58.71 46.24 82.29 80.72 77.50 71.04'),
 ('W6A6 SmoothQuant', '80.25 57.92 45.50 80.22 80.18 74.76 69.80'),
 ('W6A6 OS+', '79.67 55.68 45.22 80.02 78.03 73.95 68.76'),
 ('W6A6 OmniQuant', '81.01 58.12 46.33 80.64 79.91 75.69 70.28'),
 ('W4A4 SmoothQuant', '64.47 40.44 29.82 59.38 39.90 52.24 47.71'),
 ('W4A4 OS+', '68.06 43.98 35.32 62.75 50.73 54.30 52.52'),
 ('W4A4 OmniQuant', '71.81 48.02 35.92 73.27 66.81 59.51 59.22')]):
    tag,name=recipe.split()
    model=["7B","13B","30B","65B"][sum(i>=j for j in [9,16,23])]
    bits="16" if tag=="FP16" else tag[1]
    rows.append((dict(method("FP16" if name=="-" else name,bits,bits),model="LLaMA-1-"+model),values))
table(8,"Table 2",[dict(benchmark=b) for b in "PIQA ARC-e Arc-c BoolQ HellaSwag Winogrande Avg.".split()],rows,
      shots="0",metric="accuracy",direction="higher",notes="Published averages retained without recalculation.")
metrics=[dict(metric="weight memory",unit="G",direction="lower"),dict(metric="running memory",unit="G",direction="lower"),dict(metric="throughput",unit="token/s",direction="higher")]
table(9,"Table 3",[dict(d,model="LLaMA-"+m) for m in ("7B","13B","30B","65B") for d in metrics],[
    (dict(method="FP"),"12.6 14.4 69.2 24.3 27.1 52.5 60.6 66.1 23.9 OOM - -"),
    (method("OmniQuant","4","16","128"),"3.8 5.7 134.2 7.0 10.0 91.3 16.7 21.7 43.6 33.0 41.0 24.3"),
    (method("OmniQuant","3","16","128"),"3.2 5.1 83.4 5.8 8.7 57.6 13.7 18.7 29.0 27.0 35.1 15.2"),
    (method("OmniQuant","2","16","128"),"2.2 4.1 83.9 4.0 7.5 92.6 9.2 14.1 36.7 18.0 25.6 24.8")],
    hardware="NVIDIA A100-80G",benchmark="MLC-LLM deployment",notes="The archived text interleaves axis labels with the FP row. Memory units follow the paper.")
coverage("Main-body Tables 1–3. Includes 70B NAN tokens, author averages and FP memory limits. Pairwise Vicuna figure and other prose not transcribed.")
