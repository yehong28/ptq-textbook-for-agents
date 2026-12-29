models=["Phi-3-mini-4k","Mixtral-8x7B","Llama-3-8B","Llama-3-70B"]
metrics=[dict(benchmark=None,metric="test perplexity",direction="lower"),
         dict(benchmark="Avg. Acc",shots="0",metric="average accuracy",direction="higher")]
for i,group in enumerate([['6.01 0.72 19.03 0.53 7.36 0.65 7.17 0.67 6.85 0.68',
 '3.84 0.78 8.95 0.66 8.40 0.52 4.29 0.76 4.20 0.77',
 '6.13 0.73 29.41 0.41 17.77 0.40 7.62 0.69 7.01 0.72',
 '2.85 0.80 487.94 0.45 nan nan 5.14 0.76 4.82 0.77'],['6.01 0.72 7.52 0.67 6.85 0.69',
 '3.84 0.78 4.42 0.76 4.22 0.76',
 '6.13 0.73 8.04 0.68 7.14 0.70',
 '2.85 0.80 5.92 0.74 4.51 0.78']],1):
    if i==1:
        settings=[dict(method="Original",effective_bits="16")]+[dict(method=m,effective_bits="3.125") for m in ["RTN","GPTQ","QuaRot","PVQ"]]
    else:
        settings=[dict(method="Original",effective_bits="16.00"),
            dict(method="PVQ",group_size="16",format="2.5-bit directions, 16-bit amplitudes",effective_bits="3.50"),
            dict(method="PVQ",group_size="16",format="3-bit directions, 4-bit amplitudes",effective_bits="3.25")]
    table(8,"Table "+str(i),[dict(c,**m) for m in settings for c in metrics],[(dict(model=m),v) for m,v in zip(models,group)],
        notes="Weight-only comparison. PPL corpus unspecified in the table. GPTQ nan is marked with an asterisk for non-PSD Hessian.")
coverage("Tables 1–2 including direction and amplitude precision. Weight-activation and runtime panels remain to check.")
