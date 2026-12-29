models="LLaMA-1-7B LLaMA-1-13B LLaMA-1-30B LLaMA-1-65B LLaMA-2-7B LLaMA-2-13B LLaMA-2-70B LLaMA-3-8B LLaMA-3-70B".split()
groups=[['6.76 - - - - - - - -',
  '- - - - - 8.54 - - -',
  '7.01 5.88 4.87 4.24 6.66 5.51 3.97 27.91 11.84',
  '6.46 5.51 4.63 3.99 6.24 5.32 - 8.22 4.81',
  '6.55 5.62 4.80 4.17 6.29 5.42 3.85 8.19 5.22',
  '6.40 5.48 4.61 3.99 6.24 5.26 3.67 7.16 4.08'],
 ['- - - - - 12.17 - - -',
  '1.9e3 781.20 68.04 15.08 4.2e3 122.08 27.27 1.9e3 4.6e5',
  '2.6e5 2.8e5 2.4e5 7.4e4 2.2e5 1.2e5 - 1.7e6 1.7e6',
  '152.31 20.44 13.01 9.51 60.45 28.14 8.78 210.00 11.90',
  '29.74 12.48 11.57 7.83 39.73 13.48 6.64 84.97 13.03',
  '24.61 17.73 12.65 7.85 25.37 49.81 NAN 44.12 11.68',
  '14.58 8.87 7.33 5.90 16.01 9.41 6.28 39.66 9.46'],
 ['6.15 5.44 4.56 3.94 6.03 5.28 3.78', '6.14 5.45 4.59 - 6.08 5.28 -', '6.07 5.37 4.34 3.72 5.94 5.11 3.35'],
 ['9.72 7.93 7.12 5.95 11.06 8.26 6.55', '13.51 7.22 6.49 - 10.87 7.64 -', '9.68 7.17 6.41 5.74 10.87 7.59 6.44']]
for i,n in [(1,9),(2,7)]:
    rows=[(dict(method="16-bit",weight_bits="16"),"5.68 5.09 4.10 3.53 5.47 4.88 3.31 5.75 2.9".split()[:n])]
    for w,g in zip("32",groups[(i-1)*2:i*2]):
        labels="OmniQuant AffineQuant SliM-LLM+" if i==2 else "APTQ LLM-MQ RTN AWQ GPTQ SliM-LLM" if w=="3" else "LLM-MQ RTN AWQ GPTQ QuIP PB-LLM SliM-LLM"
        for m,v in zip(labels.split(),g):
            d=dict(method=m,weight_bits=w)
            if m.startswith("SliM-LLM"):
                d.update(calibration="128 WikiText2 samples, 2048 tokens each",training="AdamW" if i==2 else "No backpropagation",
                    format="Per-channel group quantization",group_size="128",hardware="1 NVIDIA A800",mixed_precision="Mixed weight precision")
            rows.append((d,v))
    table(8,"Table "+str(i),[dict(model=m) for m in models[:n]],rows,benchmark="WikiText2",metric="perplexity",direction="lower",
        notes="Nominal weight precision in the table. Dashes mark results or source code unavailable to the authors.")
metrics=[dict(benchmark="deployment",metric="WM",unit="G",direction="lower"),
         dict(benchmark="deployment",metric="RM",unit="G",direction="lower"),
         dict(benchmark=None,metric="perplexity",direction="lower"),
         dict(benchmark="deployment",metric="throughput",unit="tokens/s",direction="higher")]
table(10,"Table 5",[dict(c,model=m) for m in [models[0],models[1],models[4]] for c in metrics],[
    (dict(method="FP16",weight_bits="16",format="FP16",group_size=None),"12.6 14.4 5.68 69.2 24.3 27.1 5.09 52.5 12.7 14.6 5.47 69.3"),
    (dict(method="GPTQ",weight_bits="3"),"3.2 5.1 6.55 83.4 5.8 8.7 5.62 57.6 3.2 5.2 6.29 56.3"),
    (dict(method="SliM-LLM",weight_bits="3"),"3.2 5.2 6.40 79.1 5.8 8.8 5.48 48.5 3.2 5.4 6.26 55.9"),
    (dict(method="GPTQ",weight_bits="2"),"2.2 4.1 152.31 83.9 4.0 7.5 20.44 92.6 2.2 4.1 60.45 83.6"),
    (dict(method="SliM-LLM",weight_bits="2"),"2.3 4.4 14.58 61.2 4.1 7.8 8.87 73.7 2.3 4.1 16.01 64.4")],
    group_size="128",hardware="NVIDIA A800",protocol="Modified AutoGPTQ CUDA kernel for mixed-precision inference",
    notes="WM and RM retain the original headers. Table 5 does not repeat the perplexity corpus. The 3-bit SliM-LLM perplexity on LLaMA-2-7B is 6.26 here and 6.24 in Table 1.")
coverage("Tables 1, 2 and 5, both quantizer comparisons and deployment measurements. Ablations and prose pending.")
