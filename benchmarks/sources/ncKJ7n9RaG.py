rows=[(dict(method="FP16",format="FP16",weight_bits="16",activation_bits="16"),"5.47 4.88 6.14 7.26 6.73 9.45")]
for (w,k),group in zip([("4","4"),("3","3"),("4","2"),("3","2")],[['6.10 5.40 8.16 8.32 7.54 13.38',
  '5.96 5.24 7.39 8.28 7.48 12.19',
  '5.91 5.25 7.29 – – –',
  '5.78 5.11 6.90 7.86 7.11 11.21',
  '5.61 4.97 6.89 7.58 6.74 10.08'],
 ['8.32 6.86 13.59 9.76 9.45 21.06', '7.54 6.14 11.42 10.07 8.15 16.20', '7.22 6.02 10.62 9.43 8.08 15.40'],
 ['8.32 6.65 12.88 9.87 9.03 19.84', '7.51 5.98 11.14 8.25 8.11 13.86', '6.98 5.79 8.73 9.04 7.66 12.59'],
 ['12.28 8.97 26.48 15.89 12.65 43.62', '11.51 7.86 17.36 13.74 10.91 27.29', '9.83 7.15 16.38 13.35 9.76 22.71']]):
    for m,v in zip(["QuaRot","SpinQuant","OSTQuant","FlatQuant","Ours"][-len(group):],group):
        rows.append((dict(method=m,weight_bits=w,activation_bits=w,kv_bits=k,calibration="128 WikiText-2 sequences, 2048 tokens" if m=="Ours" else None),v))
table(8,"Table 2",[dict(benchmark=b,model=m) for b in ["WikiText-2","C4"] for m in ["LLaMA-2-7B","LLaMA-2-13B","LLaMA-3-8B"]],
    rows,metric="perplexity",direction="lower")
coverage("Table 2. Zero-shot task, latency, ablation and narrative results remain to check.")
