def tasks(model):
    return [dict(model=model,benchmark=t,metric=m,direction="higher") for t,m in
        [("GSM8k","Accuracy"),("CoQA","Accuracy"),("TruthfulQA","BLEU")]]
cache=dict(benchmark="Cache",metric="Average KV size relative to FP16",unit="%",direction="lower")
table(7,"Table 1",[dict(model="Across models",**cache)]+tasks("LLaMA3-8B")+tasks("LLaMA2-13B")+tasks("Mistral-7B"),[
    (dict(method="FP16",kv_bits="16"),"100 53.98 67.35 43.45 29.64 66.37 30.23 42.61 67.30 41.00"),
    (dict(method="KCVT Quant",kv_bits="3"),"20.75 32.22 64.28 32.68 17.97 62.27 32.80 34.87 63.27 35.01"),
    (dict(method="GEAR",kv_bits="4",protocol="s = 2%, r = 4"),"31.00 54.44 68.00 42.35 29.57 66.88 30.84 41.85 67.67 40.39"),
    (dict(method="HEX-3",kv_bits="3"),"25.35 55.42 66.97 42.47 29.64 65.22 29.50 41.62 65.00 42.72"),
    (dict(method="HEX-4",kv_bits="4"),"31.50 55.34 66.98 40.88 28.96 66.23 29.87 41.92 66.83 41.37")
],notes="KV size is a single shared column. The first model label is separated from the other two in the text extraction.")
table(7,"Table 2",[cache]+tasks("LLaMA-2 13B"),[
    (dict(method="FP16",kv_bits="16"),"100 29.64 66.37 30.23"),
    (dict(method="KCVT Quant",kv_bits="3"),"20.75 17.97 62.27 32.80"),
    (dict(method="KIVI-4",kv_bits="4"),"34.20 23.65 66.38 29.49"),
    (dict(method="KIVI-2",kv_bits="2"),"21.70 20.77 66.23 29.84"),
    (dict(method="HEX3 (KCVT)",kv_bits="3"),"25.35 29.64 65.22 29.50"),
    (dict(method="HEX4 (KCVT)",kv_bits="4"),"31.50 28.96 66.23 29.87")
],model="LLaMA-2 13B",notes="Model follows the Table 2 caption. Several results repeat Table 1.")
table(8,"Table 3",[dict(benchmark="LongBench",split=t,metric="Score",direction="higher") for t in
    "NarrQA Qasper MFQA-en MFQA-zh HotpotQA 2WikiMQA MuSiQue DuReader GovReport QMSum MultiNews VCSUM TRec TriviaQA SAMSum LSHT PCount PR-en PR-zh LCC RBench".split()
]+[cache,dict(benchmark="LongBench",metric="Avg. Acc",direction="higher")],[
    (dict(method=m,kv_bits=b),v) for m,b,v in zip(["FP16","HEX3","HEX4 append","HEX4 full"],["16","3","4","4"],['17.30 9.08 22.37 19.33 8.24 10.00 4.27 23.16 26.82 20.66 5.82 9.91 63.00 84.92 41.46 20.25 1.50 5.77 8.00 58.70 62.30 100 '
 '24.90',
 '18.90 7.50 18.21 17.52 8.02 8.03 3.66 21.37 19.39 20.66 8.09 6.85 54.50 83.19 42.29 18.50 2.75 4.92 7.50 54.78 58.86 26.45 '
 '23.12',
 '17.18 8.76 22.74 20.61 8.02 10.00 4.74 23.59 26.90 21.11 6.80 8.46 60.50 85.17 40.62 20.00 1.10 5.92 10.12 58.11 62.00 32.70 '
 '24.88',
 '17.54 8.95 22.15 20.78 7.76 10.47 4.74 22.33 26.85 21.19 6.76 9.59 62.50 84.83 42.26 20.00 2.50 5.58 7.75 57.92 61.98 32.70 '
 '24.97'])
],model="Llama-3-8B-Instruct",notes="Caption names Llama-3-8B-Instruct. The introduction to §4.3 mentions LLaMA-2 7B. Verify checkpoint before comparing.")
coverage("Tables 1–3 on pp. 7–8 including both LongBench aggregates. Checkpoint caveat in Table 3. Subsequent ablations, figures and appendix omitted.")
