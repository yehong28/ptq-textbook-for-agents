# DualQuant. Blocks are transposed back to one row per method.
ppl=[['5.73 7.11 12.06 7.97 11.99 19.69',
  '5.57 6.83 12.46 7.73 11.51 20.24',
  '5.68 6.98 13.37 7.91 11.75 21.99',
  '5.61 6.83 12.36 7.80 11.45 20.68',
  '6.20 7.05 12.67 8.89 12.10 20.96',
  '5.56 6.73 11.88 7.71 11.35 19.23'],
 ['5.97 7.63 17.43 8.28 12.92 29.72',
  '5.74 7.28 17.18 7.97 12.28 28.17',
  '5.91 7.48 15.79 8.31 12.60 26.86',
  '8.58 20.87 174.71 14.33 34.40 261.27',
  '12.20 8.76 21.16 17.35 15.36 35.50',
  '5.76 7.15 13.44 7.94 11.98 21.86'],
 ['7.29 7.62 14.35 11.45 12.84 23.76',
  '6.44 7.82 13.57 9.10 12.94 22.26',
  '6.77 7.44 13.94 10.67 12.51 23.11',
  '32.88 52.76 135.57 71.64 62.52 194.51',
  '11.04 8.27 15.91 14.63 14.00 26.76',
  '6.38 7.35 13.13 9.70 12.70 21.66'],
 ['5.70 9.04 14.10 7.92 16.17 23.56',
  '6.51 22.79 15.90 9.53 41.31 26.33',
  '5.53 7.32 12.40 7.63 12.30 20.26',
  'Div† Div† Div† Div† Div† Div†',
  'Div† Div† Div† Div† Div† Div†',
  '5.54 6.83 10.91 7.64 11.53 17.45']]
acc=[['54.89 56.44 77.86 77.40 68.90',
  '55.78 56.65 78.51 77.19 69.06',
  '55.24 55.93 77.31 77.44 68.75',
  '55.50 56.68 77.09 77.65 67.72',
  '54.21 56.16 77.04 77.40 70.17',
  '55.61 56.83 77.37 77.68 69.77'],
 ['50.94 55.06 76.39 74.79 68.27',
  '52.30 55.31 76.77 73.82 69.61',
  '52.93 54.83 76.61 75.88 66.14',
  '30.32 42.41 68.55 63.26 58.33',
  '43.53 50.16 74.76 71.17 67.48',
  '53.53 55.28 77.37 76.89 70.32'],
 ['51.51 54.17 76.71 76.43 68.03',
  '49.85 52.75 76.39 75.34 68.11',
  '51.60 54.11 76.12 73.86 70.09',
  '25.36 37.60 64.36 54.21 55.64',
  '48.69 52.81 75.84 77.19 68.90',
  '52.10 54.66 76.77 76.22 69.69'],
 ['43.87 53.02 74.81 71.80 65.67',
  '31.19 45.10 71.06 63.17 62.75',
  '55.67 55.60 77.53 75.80 68.90',
  '25.51 25.41 53.43 24.62 49.17',
  '57.76 56.65 78.24 77.90 71.67']]
formats=[("INT4","64"),("MXINT4","32"),("MXFP4","32"),("NVFP4","16")]
def block(data,classification=False):
    for (fmt,g),panel in zip(formats,data):
        names=["RTN","AWQ+","SmoothQuant","SINQ+","QuaRot","DualQuant"]
        if classification and fmt=="NVFP4":
            names.remove("QuaRot")
        for name,s in zip(names,panel):
            d=dict(method=name,weight_bits="4",activation_bits="4",format=fmt,group_size=g)
            d["calibration"]="256 samples" if name in ("AWQ+","SmoothQuant") else "calibration-free"
            yield d,s
models=["Llama-2-7B","Llama-3.1-8B","Llama-3.2-1B"]
bf=dict(method="BF16",weight_bits="16",activation_bits="16",format="BF16")
table(7,"Table 1",[dict(model=m,benchmark=b) for b in ("WikiText-2","C4") for m in models],
      [(bf,"5.11 5.62 8.67 7.04 8.82 13.53"),*block(ppl)],metric="perplexity",direction="lower",notes="Div† denotes degeneration, PPL > 1000.")
table(8,"Table 2",[dict(benchmark=b) for b in ("MMLU","HellaSwag","PIQA","ARC-Easy","WinoGrande")],
      list(block(acc,True)),metric="accuracy",direction="higher",unit="%",model="Llama-3.1-8B",shots="0")
q=dict(method="DualQuant",format="INT4",group_size="64",weight_bits="4",activation_bits="4",mixed_precision="Unquantized embedding and lm_head")
mem=dict(metric="memory",direction="lower",unit="GB")
speed=dict(metric="throughput",direction="higher",unit="tok/s")
table(9,"Table 3",[dict(benchmark=mode,protocol="batch "+b+", "+context) for mode,context in
      [("prefill","82-token prompt without cache"),("decode","100 generated tokens, 182-token KV cache")] for b in ["1","16"]],[
      (dict(bf,**mem),"16.33 16.66 16.34 16.75"),(dict(q,**mem),"6.25 6.58 6.26 6.67"),
      (dict(q,metric="memory reduction",direction="higher",unit="×"),"2.61 2.53 2.61 2.51"),
      (dict(bf,**speed),"3904.6 8940.3 56.6 694.5"),(dict(q,**speed),"6421.4 22003.4 83.7 964.1"),
      (dict(q,metric="speedup",direction="higher",unit="×"),"1.64 2.46 1.48 1.39")],
      hardware="RTX 4090",model="Llama-3.1-8B")
coverage("Tables 1–3 including divergent combinations, zero-shot tasks, packed memory and throughput. Table 2 omits QuaRot for NVFP4. Scale and layer ablations remain open.")
