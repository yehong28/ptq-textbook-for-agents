models="LLaMA-2-7B LLaMA-2-13B LLaMA-2-70B LLaMA-3-8B LLaMA-3-70B".split()
rows=[(dict(method="FP16",format="FP16",weight_bits="16",activation_bits="16"),"5.47 4.88 3.32 6.14 2.86 7.26 6.73 5.71 9.45 7.17")]
for q,names,group in [("RTN","SmoothQuant OmniQuant AffineQuant QuaRot SpinQuant FlatQuant",['83.12 35.88 26.01 210.19 9.60 77.27 43.19 34.61 187.93 16.90',
 '14.74 12.28 - - - 21.40 16.24 - - -',
 '12.69 11.45 - - - 15.76 13.97 - - -',
 '8.56 6.10 4.14 10.60 55.44 11.86 8.67 6.42 17.19 79.48',
 '6.14 5.44 3.82 7.96 7.58 9.19 8.11 6.26 13.45 15.39',
 '5.79 5.12 3.55 6.98 3.78 7.79 7.09 5.91 11.13 7.86']),
                      ("GPTQ","QUIK-4B QuaRot SpinQuant FlatQuant",['8.87 7.78 6.91 - - - - - - -',
 '6.10 5.40 3.79 8.16 6.60 8.32 7.54 6.12 13.38 12.87',
 '5.96 5.24 3.70 7.39 6.21 8.28 7.48 6.07 12.19 12.82',
 '5.78 5.11 3.54 6.90 3.77 7.86 7.11 5.92 11.21 7.93'])]:
    for name,v in zip(names.split(),group):
        rows.append((dict(method=name+" + "+q,weight_bits="4",activation_bits="4",
            calibration="128 WikiText-2 sentences, 2048 tokens each, batch 4" if name=="FlatQuant" else None,
            format="Symmetric per-channel weights and per-token activations" if name=="FlatQuant" else None),v))
table(7,"Table 1",[dict(model=m,benchmark=b) for b in ("WikiText-2","C4") for m in models],rows,metric="perplexity",direction="lower")
table(7,"§4 calibration",[dict(metric="GPU memory",unit="GB"),dict(metric="duration",unit="hours")],
    [(dict(model="LLaMA-3-8B"),"26 0.9")],benchmark="calibration",direction="lower",method="FlatQuant",hardware="single GPU",notes="Both values are approximate.")
coverage("Table 1 and the calibration-cost passage. Downstream, MT-Bench and further efficiency results remain to check.")
