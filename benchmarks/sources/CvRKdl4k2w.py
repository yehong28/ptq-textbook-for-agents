# OffQ. First model pair only, with explicit model headings.
rows=[]
for method,v in [('16-bit', '6.1 67.09 2.9 73.09'),
 ('GPTQ', '166.3 39.79 11655 34.90'),
 ('QUIK', '14.2 51.60 8.0 58.15'),
 ('QuaRot', '7.8 62.10 5.7 67.56'),
 ('SpinQuant', '7.4 63.76 6.2 65.68'),
 ('DFRot', '7.91 62.35 5.03 68.98'),
 ('KurTail', '7.2 64.63 4.2 70.69'),
 ('OSTQuant', '7.29 64.70 4.01 71.16'),
 ('ResQ', '7.1 63.91 4.1 71.14'),
 ('OffQ', '6.98 65.49 3.88 70.63')]:
    d=dict(method=method)
    if method=="16-bit":
        d.update(weight_bits="16")
    else:
        d.update(weight_bits="4",activation_bits="4",kv_bits="4")
    if method!="OffQ":
        d["notes"]="Quoted from individual method paper." if method in ("DFRot","KurTail","OSTQuant") else "Quoted from Saxena et al. (2025)."
    rows.append((d,v))
metrics=[dict(benchmark="WikiText",metric="perplexity",direction="lower"),
         dict(benchmark="ARC-e, ARC-c, BoolQ, HellaSwag, OpenBookQA, PIQA, SIQA, WinoGrande",shots="0",metric="average accuracy",direction="higher")]
table(6,"Table 1",[dict(metric,model=m) for m in ["Llama-3-8B","Llama-3-70B"] for metric in metrics],rows)
coverage("Table 1, Llama-3-8B and 70B only. Other header groups interleave in the extracted text. Additional model columns, ablations and figures remain open.")
