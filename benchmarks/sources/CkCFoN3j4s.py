# Locret. Section 4 describes the two tasks and the HF cache baseline.
methods=["FullAttn","InfLLM","HF-2bits","SirLLM","MInference","Locret"]
models=["Phi-3-mini-128K","Llama-3.1-8B-instruct"]
for i,block in enumerate([['98.64 97.12 17.92 11.16 55.46 14.83 8.00 23.10 17.43 38.18',
  '100.00 97.12 14.35 4.97 38.86 11.04 3.50 25.38 15.14 34.48',
  '0.00 0.00 13.80 1.44 1.75 0.20 0.50 0.00 0.57 2.03',
  '3.39 3.39 21.06 6.32 44.98 11.99 5.00 22.34 21.71 15.58',
  '99.32 95.93 14.44 8.11 40.61 10.60 9.00 15.48 15.43 32.25',
  '100.00 97.46 16.82 7.61 46.29 11.31 10.00 27.92 29.71 34.73'],
 ['100.00 99.32 26.79 15.06 68.12 13.40 17.00 20.56 34.00 43.81',
  '100.00 100.00 24.24 14.21 51.97 10.76 11.00 26.25 35.71 41.57',
  '36.78 6.95 8.77 4.05 27.95 3.09 5.50 13.20 22.00 14.25',
  '1.69 1.69 25.60 8.95 55.46 10.38 9.50 23.10 3.71 15.56',
  '100.00 98.47 20.64 14.35 59.83 12.20 20.50 25.89 35.43 43.03',
  '100.00 99.49 27.28 20.90 58.82 11.85 13.00 27.16 32.86 43.48'],
 ['8.89 59.14 30.34 17.59 16.05 14.51 24.42',
  '5.56 34.32 14.53 14.80 13.31 14.81 16.22',
  '0.00 1.69 6.40 2.04 2.73 3.34 2.70',
  '8.89 37.92 20.89 14.51 13.70 14.46 18.40',
  '7.78 25.21 26.64 15.14 15.78 14.87 17.57',
  '8.89 51.49 22.23 16.42 14.86 14.06 21.33'],
 ['10.0 66.84 38.91 23.11 18.76 16.86 29.08',
  '6.67 54.77 33.76 20.35 17.62 16.73 24.98',
  '1.11 29.79 18.98 9.46 14.02 13.73 14.52',
  '5.56 58.00 35.41 21.21 17.32 16.44 25.66',
  '7.78 31.80 36.93 19.44 18.14 16.76 21.81',
  '8.89 63.03 37.21 23.59 18.17 16.87 27.96']]):
    names=["R.PassKey","R.Number","E.Sum","E.QA","E.MC","Z.QA","E.Dia","C.Debug","M.Find","Avg."] if i<2 else [
        "CodeU","NQ","CUAD","NarrativeQA","QMSum","SPACE","Avg."]
    table(9,"Table 3",[dict(benchmark=("∞Bench" if i<2 else "L-Eval"),split=n) for n in names],[
        (dict(method=m,kv_bits="2" if m=="HF-2bits" else None),v) for m,v in zip(methods,block)
    ],metric="Score",direction="higher",model=models[i%2])
for model,block in zip(models,[['- 128K OOM',
  '2276.38 128K 99.83',
  '- 128K OOM',
  '2352.20 128K 1.69',
  '- 128K OOM',
  '5080.85 128K 100.00',
  '1098.51 30K 0.00',
  '4099.92 14K 13.56'],
 ['- 128K OOM',
  '2287.66 128K 100.00',
  '1365.51 128K 35.59',
  '1589.75 128K 1.69',
  '- 128K OOM',
  '3209.10 128K 100.00',
  '3680.06 30K 26.78',
  '5135.74 25K 20.34']]):
    table(10,"Table 4",[
        dict(metric="Inference speed",unit="tok/s"),
        dict(metric="Context length after truncation"),
        dict(metric="Accuracy")
    ],[(dict(method=m,kv_bits="2" if m.startswith("HF-2") else None,
             protocol="Middle tokens removed" if m.endswith("*") else "Original context"),v)
        for m,v in zip(methods+["HF-2bits *","MInference *"],block)
    ],benchmark="∞Bench",split="R.PassKey",model=model,direction="higher",hardware="Nvidia 4090",
        notes="Speed counts input and output tokens together. Chunked prefill uses the largest chunk for unstarred runs. OOM is a failed run.")
table(9,"§4.3 KV cache memory",[dict(metric="KV cache memory",unit="GB")],[
    (dict(method="Full KV cache"),"48"),
    (dict(method="HF-2bits",kv_bits="2"),"6")
],model="Phi-3-mini-128K",hardware="Single Nvidia 4090",benchmark="∞Bench",split="R.PassKey",
    direction="lower",notes="Cache only. Intermediate conversions cause HF-2bits to fail despite the smaller cache.")
coverage("Tables 3 and 4, pp. 9–10, including shortened contexts and p. 9 cache memory passage. Earlier training experiments, memory plots and supplements not transcribed.")
