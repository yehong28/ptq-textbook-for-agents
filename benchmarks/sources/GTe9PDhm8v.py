# TesseraQ. The paper labels LLaMA-3 and LLaMA-3.1 separately.
llama="LLaMA-1-7B LLaMA-1-13B LLaMA-1-30B LLaMA-1-65B LLaMA-2-7B LLaMA-2-13B LLaMA-2-70B LLaMA-3-8B LLaMA-3-70B".split()
fp=dict(method="FP16",weight_bits="16",activation_bits="16",format="FP16")
def run(name,w,g,cal):
    d=dict(method=name,weight_bits=w,group_size=g,activation_bits="16")
    if name.startswith("TesseraQ"):
        d.update(calibration=cal+" training, 512 segments of 2048 tokens",training="20 PAR iterations, 250 steps per iteration, Adam, lr 1e-3")
    return d
rows=[(fp,"5.68 5.09 4.10 3.53 5.47 4.88 3.31 6.14 2.85")]
for (w,g),data in zip([("2","128"),("2","64"),("3",None),("3","128"),("4",None)],[['44.01 15.60 10.92 9.51 36.77 28.14 NAN 226.7 16.06',
  '16.25 8.14 6.62 5.61 16.10 9.29 5.32 17.43 30.89',
  '13.08 10.02 7.46 6.08 14.65 8.93 5.72 334.1 10.98',
  '641.8 8.36 7.13 5.52 NAN 7.64 NAN - -',
  '9.72 7.93 7.12 5.95 11.06 8.26 6.55 - -',
  '6.92 6.07 5.26 4.83 6.82 5.92 4.73 10.03 7.47'],
 ['22.10 10.06 8.54 8.31 20.85 22.44 NAN 86.32 11.78',
  '11.44 7.70 6.23 5.26 15.30 9.17 5.19 16.58 21.50',
  '10.65 8.66 6.65 5.58 11.87 7.81 5.30 53.07 9.04',
  '8.90 7.34 6.59 5.65 9.62 7.56 6.11 - -',
  '6.78 5.97 5.18 4.70 6.67 5.81 4.60 9.28 6.96'],
 ['8.06 6.76 5.84 5.06 8.37 6.44 4.82 16.84 18.94',
  '6.15 5.45 4.53 4.01 6.13 5.35 3.72 7.54 5.22',
  '8.49 6.38 5.89 6.03 14.17 6.42 4.22 11.79 12.28',
  '6.49 5.68 4.74 4.04 6.58 5.58 3.92 - -',
  '5.99 5.35 4.44 3.89 5.84 5.16 3.68 7.46 5.12'],
 ['6.55 5.62 4.80 4.17 6.29 5.42 3.85 9.58 5.25',
  '6.07 5.41 4.48 3.92 5.99 5.28 3.65 7.42 4.98',
  '6.38 5.52 4.59 3.92 6.19 5.30 3.72 8.24 4.63',
  '6.28 5.45 4.50 3.90 8.09 5.23 3.68 - -',
  '6.15 5.44 4.56 3.94 6.03 5.28 3.78 - -',
  '5.95 5.32 4.40 3.82 5.71 5.11 3.61 6.90 4.13'],
 ['6.13 5.40 4.48 3.83 5.83 5.13 3.58 7.28 4.94',
  '5.78 5.20 4.24 3.65 5.61 5.00 3.42 6.57 3.59',
  '5.99 5.24 4.30 3.71 5.82 5.07 3.49 7.09 5.19',
  '5.86 5.21 4.25 3.71 5.74 5.02 3.47 - -',
  '5.93 5.21 4.23 3.65 5.81 5.00 3.40 - -',
  '5.78 5.17 4.20 3.63 5.56 4.96 3.40 6.48 3.33']]):
    names=["GPTQ","GPTQ (QuaRot init)","AWQ"]+(["SignRound"] if g=="128" else [])+["OmniQuant"]+(["SignRound"] if w=="4" else [])+["TesseraQ (AWQ init)"]
    rows.extend((run(m,w,g,"WikiText2"),v) for m,v in zip(names,data))
table(6,"Table 1",[dict(model=m) for m in llama],rows,metric="perplexity",direction="lower",benchmark="WikiText2")
tasks=["PiQA","ArcE","ArcC","HellaSwag","WinoGrande","Avg."]
for model,values in zip(["LLaMA-2-7B","LLaMA-3.1-8B","LLaMA-3.1-70B"],[['78.07 76.34 43.51 57.17 69.21 64.87',
  '58.21 33.75 19.79 29.60 51.30 38.53',
  '67.73 55.47 28.74 41.37 59.27 50.52',
  '64.79 51.13 24.83 40.30 56.90 47.59',
  '72.96 65.99 32.25 47.35 61.01 55.92',
  '75.13 70.03 35.83 50.17 65.19 59.27',
  '76.65 73.69 40.52 54.43 66.61 52.39',
  '76.71 73.56 41.63 54.79 67.64 62.87',
  '76.93 74.66 39.59 54.95 67.16 62.66',
  '76.82 75.25 42.92 55.33 68.27 63.72',
  '77.58 74.45 41.46 55.47 68.90 63.59'],
 ['80.08 81.43 51.19 59.95 73.55 69.25',
  '53.86 26.55 20.64 27.87 53.35 36.46',
  '57.34 35.18 18.26 28.05 53.27 38.42',
  '75.68 68.98 35.66 50.21 66.29 59.37',
  '77.53 75.04 43.60 56.15 71.66 64.80',
  '77.91 77.77 44.62 54.89 70.56 65.15',
  '79.27 79.46 47.35 57.80 72.93 67.36'],
 ['83.13 87.12 60.92 66.47 79.56 75.44',
  '65.83 49.54 26.19 42.74 61.33 49.11',
  '73.45 68.01 40.27 48.11 62.19 58.40',
  '78.23 78.70 47.35 57.91 71.74 66.79',
  '80.79 82.70 55.54 63.18 77.03 71.85',
  '81.72 84.89 55.98 63.71 78.68 72.99',
  '82.86 85.52 58.70 64.99 78.37 74.09']]):
    methods=["GPTQ","AWQ"]+(["OmniQuant","SignRound"] if model=="LLaMA-2-7B" else [])+["TesseraQ (AWQ init)"]
    table(7,"Table 2",[dict(benchmark=b) for b in tasks],list(zip([fp]+[run(m,w,"128","C4") for w in "23" for m in methods],values)),
        model=model,metric="accuracy",direction="higher",evaluator="lm eval 0.4.2",
        notes="Average as printed. GPTQ W3A16 on LLaMA-2-7B prints 52.39 despite the component scores.")
ppl=[dict(benchmark=b,metric="perplexity",direction="lower") for b in ["WikiText2","C4"]]+[dict(benchmark="Avg.",metric="accuracy",direction="higher")]
rows=[(fp,"5.68 7.08 62.30 5.47 6.97 64.87 6.24 9.54 69.25")]
for w,values in zip("43",[['6.16 7.70 60.17 6.14 - - - - -',
  '8.37 11.44 55.38 14.19 19.72 47.57 17.83 28.08 51.83',
  '6.16 8.37 61.37 6.16 8.44 61.45 8.39 13.24 62.87',
  '6.27 8.07 61.92 6.23 8.23 61.75 8.05 12.62 65.12'],
 ['11.77 15.43 49.28 - - - - - -',
  '2315 1665 35.53 10996 10940 35.18 91551 65662 35.25',
  '11.57 13.89 50.82 14.54 20.76 44.62 93.08 104.73 37.87',
  '10.79 13.68 51.10 13.90 15.08 50.13 27.80 30.81 47.33']]):
    for name,v in zip(["Atom","QuaRot","GPTQ (QuaRot init)","TesseraQ (QuaRot init)"],values):
        rows.append((dict(method=name,weight_bits=w,activation_bits=w,group_size="128" if name=="Atom" else None,
            format="Per-channel weights and per-token activations" if name!="Atom" else None),v))
table(8,"Table 3",[dict(col,model=m) for m in ["LLaMA-7B","LLaMA-2-7B","LLaMA-3.1-8B"] for col in ppl],rows)
table(8,"Table 4",[dict(benchmark="calibration",metric="runtime",direction="lower",unit="h"),
    dict(benchmark="calibration",metric="GPU memory",direction="lower",unit="GB")]+[dict(c,calibration=d) for d in ["WikiText2","C4"] for c in ppl],
    [(dict(protocol=setting),cost+" "+v) for (setting,cost),v in zip([("128 samples, batch 1","3.2 17.5"),("256 samples, batch 2","3.9 28.6"),
        ("512 samples, batch 2","4.0 40.4"),("512 samples, batch 4","6.0 65.4")],['7.33 11.39 56.58 8.54 10.83 56.87',
 '7.10 11.16 57.17 8.32 10.66 57.85',
 '7.14 11.22 57.42 8.22 10.47 58.56',
 '6.82 10.77 58.35 8.05 10.29 59.27'])],model="LLaMA-2-7B",method="TesseraQ",weight_bits="2",activation_bits="16",group_size="128")
coverage("Tables 1–4 excluding the ungrouped W2A16 block of Table 1 and first six W4A4 rows of Table 3 where flattened headers outnumber values. Other ablations and narrative results pending.")
