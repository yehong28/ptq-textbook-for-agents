# BRQ
def cfg(m):
    return dict(method=m,format=m if m in ("FP16","BINT4") else "MXFP4",
                weight_bits="16" if m=="FP16" else "4")
cols=[dict(benchmark="WikiText2",metric="Perplexity",direction="lower"),
      dict(benchmark="PIQA, WinoGrande, OpenBookQA, ARC-Easy and ARC-Challenge",metric="Average accuracy",direction="higher",shots="0")]
models=["LLaMA-2 7B","LLaMA-2 13B","LLaMA-3 8B","LLaMA-3.2 1B","LLaMA-3.2 3B","Mistral 7B"]
table(4,"Table 1",[dict(model=model,**c) for model in models for c in cols],
    [(cfg(m),v) for m,v in [('FP16', '5.47 62.59 4.88 64.89 6.14 65.85 9.75 53.81 7.81 61.60 5.25 66.73'),
 ('BINT4', '5.94 61.30 5.16 63.32 7.40 63.12 13.56 48.36 9.29 57.47 5.63 65.28'),
 ('RTN', '7.08 57.26 5.90 61.40 8.23 60.61 15.91 46.89 10.27 55.22 6.56 62.86'),
 ('GPTQ', '6.56 59.27 5.41 62.91 7.68 61.48 13.35 48.52 9.50 55.40 6.00 63.34'),
 ('SmoothQuant', '7.04 57.18 5.73 61.52 8.11 61.22 16.86 46.48 10.38 55.05 6.49 62.96'),
 ('QuaRot', '13.09 50.32 7.03 59.09 9.56 59.26 17.86 45.42 13.36 51.60 6.65 60.33'),
 ('QuaRot +', '6.29 58.35 5.57 61.57 7.68 61.57 12.78 48.83 9.92 55.91 5.73 63.66'),
 ('OmniQuant', '6.56 56.67 5.43 61.89 8.16 60.47 14.32 48.17 9.85 55.76 6.37 61.82'),
 ('SpinQuant', '5.99 59.24 5.20 62.78 7.62 61.93 12.72 49.09 9.85 56.19 5.68 63.79')]],notes="QuaRot + incorporates GPTQ.")
for idx,block in enumerate([['6.14 65.85 7.40 63.12 8.23 60.61 7.68 61.48 7.68 61.57 7.14 63.54',
  '9.75 53.81 13.56 48.36 15.91 46.89 13.35 48.52 12.78 48.83 11.95 49.87',
  '7.81 61.60 9.29 57.47 10.27 55.22 9.50 55.40 9.92 55.91 9.41 56.88',
  '5.25 66.73 5.63 65.28 6.56 62.86 6.00 63.34 5.73 63.66 5.59 64.19',
  '9.87 58.83 13.98 53.98 16.61 52.69 13.94 53.13 12.80 53.50 12.15 54.83',
  '8.03 61.91 10.32 58.03 11.03 57.77 10.20 58.23 9.65 58.27 9.48 59.68'],
 ['6.14 65.85 7.62 61.93 7.14 63.54 7.13 63.39',
  '9.75 53.81 12.72 49.09 11.95 49.87 11.93 50.00',
  '7.81 61.60 9.85 56.19 9.41 56.88 9.08 57.29',
  '5.25 66.73 5.68 63.79 5.59 64.19 5.57 64.26',
  '9.87 58.83 12.64 53.57 12.15 54.17 11.95 55.07',
  '8.03 61.91 9.58 59.09 9.48 59.68 9.46 59.65']]):
    methods=["FP16","BINT4","RTN","GPTQ","QuaRot +","BRQ"] if idx==0 else ["FP16","SpinQuant","BRQ","BRQ Spin"]
    table(9,"Table "+str(idx+2),cols,[
        (dict(model=model,**cfg(m)),v.split()[j*2:j*2+2])
        for model,v in zip(["LLaMA 3 8B","LLaMA 3.2 1B","LLaMA 3.2 3B","Mistral 7B","Qwen2.5 1.5B","Qwen2.5 3B"],block)
        for j,m in enumerate(methods)
    ],notes="Randomized BRQ includes GPTQ. Qwen2.5 1.5B BRQ average differs across Tables 2 and 3 (54.83 vs 54.17).")
table(10,"Table 4",[dict(metric="Prefill latency",unit="ms"),dict(metric="Overhead vs MXFP4",unit="%")],[
    (dict(method=m,protocol="Batch "+("1" if j<3 else "8")+", length "+n),v.split()[2*j:2*j+2])
    for n,v in zip(["512","1024","2048","4096"],['243.09 - 260.18 7.03 253.35 4.22 732.34 - 789.13 7.75 763.72 4.28',
 '339.31 - 362.91 6.96 353.30 4.12 1444.37 - 1547.36 7.13 1499.30 3.80',
 '584.31 - 618.43 5.84 604.25 3.41 3449.58 - 3646.83 5.72 3554.16 3.03',
 '1274.84 - 1334.03 4.64 1307.10 2.53 8699.71 - 9032.39 3.82 8816.30 1.34'])
    for j,m in enumerate(["MXFP4","QuaRot","BRQ"]*2)
],benchmark="Prefill",format="MXFP4",model="LLaMA-2 7B",hardware="NVIDIA A800, PyTorch, CUDA 12.4",direction="lower")
coverage("Tables 1–4 including prefill, pp. 4, 9, 10. Repeated comparisons retained. Figures, remaining passages and appendices omitted.")
