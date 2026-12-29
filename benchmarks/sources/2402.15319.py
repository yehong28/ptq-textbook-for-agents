# GPTVQ. Distinct evaluation splits and context lengths in the same paper.
table(7,"Table 1",[dict(metric="footprint",unit="GB",direction="lower"),dict(metric="throughput",unit="tok/s",direction="higher")],[
    (dict(method="llama.cpp Q4_0",format="INT4",weight_bits="4",group_size="32",effective_bits="4.5"),"4.64 17.95±1.01"),
    (dict(method="Ours INT4",format="INT4",weight_bits="4",group_size="128",effective_bits="4.125"),"4.33 23.81±0.27"),
    (dict(method="GPTVQ",format="VQ 2D",group_size="8192",effective_bits="3.125"),"3.52 26.15±0.31")],
    model="Llama-v3-8B",benchmark="token generation",hardware="Snapdragon X Elite CPU",protocol="Windows, Clang 18.1 with Polly, end-to-end")
models=["Llama-v2-7B","Llama-v2-13B","Llama-v2-70B","Llama-v3-8B","Llama-v3-70B","Mistral-7B-v0.1","Mixtral-MoE-8x7B-v0.1"]
wiki=dict(benchmark="WikiText2",metric="perplexity",direction="lower")
def acc(m,five):
    return dict(model=m,benchmark="PIQA, ARC-easy, ARC-challenge, HellaSwag, WinoGrande"+("" if five else ", BoolQ"),
                metric="average accuracy",shots="0",evaluator="LLM-evaluation-harness",direction="higher")
rows=[]
for i,(m,s) in enumerate([('FP16', '5.47 4.88 3.31 6.1 2.9 5.25 3.84 70.5 73.2 68.6 75.7 75.9'),
 ('RTN', '4e3 122 27.3 2e3 5e5 1e3 4e3 36.9 42.1 36.0 37.8 38.3'),
 ('GPTQ', '36.8 28.1 6.74 2e2 11.9 15.7 14.1 41.4 46.6 36.2 41.9 44.5'),
 ('AWQ', '2e5 1e5 - 2e6 2e6 - - - - - - -'),
 ('OQ', '11.1 8.26 6.55 - - - - - - - - -'),
 ('Ours 1D', '12.2 7.40 5.03 15.9 9.37 14.0 8.37 47.8 61.8 41.1 42.8 54.9'),
 ('Ours 2D', '7.77 6.52 4.72 11.3 7.37 7.53 5.92 58.6 64.5 53.9 64.5 64.4'),
 ('Ours 4D', '7.18 6.07 4.44 9.94 6.59 6.89 5.28 60.5 65.7 57.3 65.7 68.7'),
 ('RTN', '432 26.2 10.3 - - 71.5 156 42.4 46.4 - 44.8 46.9'),
 ('GPTQ', '20.9 22.4 NAN - - 14.2 10.1 47.5 54.2 - 51.8 48.8'),
 ('AWQ', '2e5 1e5 - - - - - - - - - -'),
 ('OQ', '9.62 7.56 6.11 - - - - - - - - -'),
 ('Ours 1D', '10.1 6.99 4.85 14.1 8.31 9.69 7.75 52.8 63.3 57.3 56.3 57.4'),
 ('Ours 2D', '7.61 6.41 4.58 10.8 6.83 7.24 5.58 61.5 64.8 60.3 65.3 65.7'),
 ('Ours 4D', '6.99 5.98 4.36 9.59 6.21 6.66 5.16 62.9 67.5 62.3 68.2 69.3'),
 ('RTN', '6.66 5.51 3.97 27.9 11.8 6.15 5.18 67.3 70.8 40.2 71.8 72.4'),
 ('GPTQ', '6.29 5.42 3.85 8.2 5.2 5.83 4.71 66.2 71.4 61.7 72.2 72.7'),
 ('AWQ', '6.24 5.32 - 8.2 4.8 - - - - - - -'),
 ('OQ', '6.03 5.28 3.78 - - - - - - - - -'),
 ('Ours 1D', '5.95 5.19 3.64 7.29 4.29 5.79 4.59 66.9 71.4 65.7 71.0 73.5'),
 ('Ours 2D', '5.83 5.12 3.58 7.00 4.04 5.51 4.27 68.3 71.2 66.1 73.9 75.1')]):
    if not i:
        rows.append((dict(method=m,format="FP16",weight_bits="16"),s))
        continue
    rate,b,g=[("2.125","2","128"),("2.25","2","64"),("3.125","3","128")][(i-1)//7]
    d=dict(method=m,weight_bits=b,effective_bits=rate)
    if m.startswith("Ours"):
        d.update(method="GPTVQ",format="VQ "+m.split()[1],calibration="128 WikiText2 train sequences, 2048 tokens",
                 notes="VQ block sizes need not equal the scalar comparison group size.")
    else:
        d.update(group_size=g)
    rows.append((d,s))
table(8,"Table 2",[dict(wiki,model=m,split="validation",protocol="sequence length 2048") for m in models]+
      [acc(models[i],i==3) for i in [0,1,3,5,6]],rows)
sota=[('QuIP#', '2.02', '8D', '8.22 52.2 -'),
 ('AQLM (no BFT)', '2.29', '8D', '7.49 58.9 18.3'),
 ('AQLM', '2.29', '8D', '6.65 60.3 35.2'),
 ('Ours', '2.25', '4D', '7.11 59.2 2.5'),
 ('AQLM (no BFT)', '2.27', '8D', '9.86 60.9 19.9'),
 ('AQLM', '2.29', '8D', '8.71 62.7 40.4'),
 ('Ours', '2.25', '4D', '9.40 60.0 2.8'),
 ('QuIP#', '2.01', '8D', '6.02 62.2 -'),
 ('AQLM (no BFT)', '2.27', '8D', '6.87 64.0 19.4'),
 ('AQLM', '2.29', '8D', '5.77 65.4 76.0'),
 ('Ours', '2.25', '4D', '6.68 62.7 2.8')]
for k,start,end in [(0,0,4),(3,4,7),(5,7,11)]:
    m=models[k]
    rows=[]
    for name,rate,fmt,v in sota[start:end]:
        d=dict(method="GPTVQ" if name=="Ours" else name,format="VQ "+fmt,effective_bits=rate)
        if name!="QuIP#":
            d.update(calibration="4096 SlimPajama samples × 2048 tokens")
        rows.append((d,v))
    table(8,"Table 3",[dict(wiki,split="test",protocol="sequence length 4096"),acc(m,True),
          dict(benchmark="compression",metric="time",direction="lower",unit="h")],rows,model=m)
table(9,"Table 4",[dict(method="INT4 b128",format="INT4",weight_bits="4",group_size="128")]+
      [dict(method="GPTVQ",format="2D VQ, "+b+" codebook",weight_bits="3",group_size="4096") for b in ("INT8","INT4")],[
    (dict(model=models[0]),"5.72 5.95 5.99"),(dict(model=models[3]),"6.73 7.00 7.29"),
    (dict(model=models[5],notes="Mistral INT4 codebook uses per-VQ-block quantization."),"5.34 5.51 5.77")],**wiki)
rows=[]
for name,bpv,adapter,fmt,s in [('FP', '16', '-', '-', '5.47 6.14 5.25 2.4 6.5 16.4'),
 ('LoRA', '16', 'Trained', '-', '4.91 5.82 5.19 40.3 62.3 56.5'),
 ('QLoRA', '2.127', 'Trained', 'NF2', '- - - n.a. - -'),
 ('LoftQ', '2.127', 'Trained', 'NF2', '- - - 20.9 - -'),
 ('Ours', '2.125', 'Frozen', 'VQ 2D', '7.18 10.73 7.25 15.5 19.3 33.4'),
 ('Ours', '2.125', 'Trained', 'VQ 2D', '6.04 8.52 6.19 33.4 50.0 50.2'),
 ('Ours', '2.125', 'Frozen', 'VQ 4D', '6.53 9.65 6.55 18.2 29.9 39.6'),
 ('Ours', '2.125', 'Trained', 'VQ 4D', '5.83 8.07 6.00 32.5 51.0 51.8'),
 ('Ours', '2.25', 'Frozen', 'VQ 2D', '6.99 10.23 6.97 17.1 24.8 35.4'),
 ('Ours', '2.25', 'Trained', 'VQ 2D', '5.97 8.32 6.13 34.8 50.2 49.3'),
 ('Ours', '2.25', 'Frozen', 'VQ 4D', '6.27 9.13 6.36 19.9 32.2 42.8'),
 ('Ours', '2.25', 'Trained', 'VQ 4D', '5.77 7.94 5.94 35.0 52.5 50.4'),
 ('QLoRA', '3.127', 'Trained', 'NF2/NF4', '- - - 32.1 - -'),
 ('LoftQ', '3.127', 'Trained', 'NF2/NF4', '- - - 32.9 - -'),
 ('Ours', '3.125', 'Frozen', 'VQ 2D', '5.25 6.71 5.46 34.8 53.9 52.3'),
 ('Ours', '3.125', 'Trained', 'VQ 2D', '5.18 6.62 5.42 37.2 55.4 57.0')]:
    d=dict(method="GPTVQ + LoRA" if name=="Ours" else name,effective_bits=bpv,format=fmt if fmt!="-" else None,
           notes="Base bpv. Frozen adapters transferred from FP16 LoRA. N.a. denotes divergent training.")
    if adapter!="-":
        d.update(training=adapter+" LoRA adapter, respective task train split")
    rows.append((d,s))
table(10,"Table 5",[dict(t,model=models[i]) for t in [wiki,dict(benchmark="GSM8k",metric="accuracy",direction="higher")] for i in [0,3,5]],
      rows,split="test")
coverage("Main-text Tables 1–5 including the final floating table on p. 10. Table 3 follows AQLM evaluation and differs from Table 2. Relative parenthetical changes, other prose and charts not fully captured.")
