# CurveTQ archived ICLR submission, Table 1. Keep the printed rate plus sign.
models=["Llama-2-7B","Qwen3-VL-4B-Instruct","Llama-3-8B-Instruct","Llama-3.1-8B-Instruct","Qwen3-VL-32B-Instruct"]
cols=[dict(model=m,benchmark="WikiText-2",metric="perplexity",direction="lower",protocol="context 4096") for m in models]
suite=["ARC-c","ARC-e","PIQA","WinoGrande"]
cols+=[dict(model=models[0],benchmark=b,shots="0",metric="mean accuracy" if i==0 else "accuracy",
            unit="%",direction="higher",protocol="Llama-2 four-task suite") for i,b in enumerate(["Four-task mean"]+suite)]
cols+=[dict(model=m,benchmark="Model-specific task suite",metric="mean accuracy",unit="%",direction="higher",
            protocol="4–34 tasks depending on checkpoint, §4. Suite composition in Appendix G.") for m in models[1:]]
two=['6.86 15.36 11.53 10.31 7.21 61.7 36.0 70.0 75.0 65.7 46.8 48.8 49.8 65.4',
 '6.73 14.21 10.99 10.02 7.09 61.8 35.5 70.0 74.5 67.0 48.0 48.8 51.5 65.0',
 '6.44 11.50 9.91 9.16 6.90 62.9 38.6 71.6 74.3 67.0 51.8 53.2 54.0 66.3',
 '6.72 13.72 11.19 10.03 7.07 61.6 35.8 68.9 74.6 67.1 47.9 48.4 48.8 65.0',
 '6.70 13.99 10.81 10.05 6.97 61.6 36.0 68.7 74.9 66.6 47.3 48.3 51.0 65.8',
 '6.49 13.99 10.22 9.42 6.93 63.1 36.7 72.0 75.8 67.9 49.8 51.1 50.9 66.1',
 '6.31 13.15 9.83 9.30 6.88 63.0 37.3 70.8 75.7 68.2 51.0 52.1 52.5 66.1',
 '10.95 21.23 19.09 18.40 – 55.8 28.9 60.7 70.1 63.6 36.8 40.1 39.8 –',
 '1567 40.75 536 530 – 37.3 21.5 26.1 52.4 49.3 17.1 × × –']
three=['5.50 10.68 8.30 7.32 6.38 65.7 42.1 75.1 77.0 68.4 58.9 58.6 60.2 69.2',
 '5.47 10.73 8.15 7.23 6.37 65.6 42.4 75.2 76.6 68.3 59.0 59.2 60.0 69.3',
 '5.42 10.28 8.16 7.09 6.32 65.9 42.1 75.8 77.5 68.1 60.0 59.9 60.9 69.7',
 '5.48 10.62 8.12 7.27 6.37 65.1 41.1 74.5 77.7 67.2 59.6 59.2 61.2 69.3',
 '5.41 10.43 8.16 7.12 6.31 66.4 41.9 76.1 77.3 70.3 60.0 59.7 61.2 69.4']
rows=[(dict(method="fp16",format="FP16",weight_bits="16",effective_bits="16"),['5.21 9.72 7.68 6.67 6.17 66.6 43.1 76.3 77.7 69.2 62.0 61.8 63.2 70.2'][0])]
for bits,vals,names,rates in [
    ("2",two,["QTIP","Proteus","CurveTQ","QTIP +g64","Proteus +g64","QTIP +start","Proteus +start","HIGGS","GPTQ (g64)"],
     ["2.00 +","2.00 +","2.29","2.25 +","2.25 +","2.19 +","2.22 +","2.25","2.25"]),
    ("3",three,["QTIP","Proteus","CurveTQ","QTIP +start","Proteus +start"],["3.00 +","3.00 +","3.29","3.16 +","3.20 +"])]:
    for name,rate,s in zip(names,rates,vals):
        cfg=dict(method=name,weight_bits=bits,effective_bits=rate,calibration="128 C4 segments of 2048 tokens",training="No fine-tuning")
        if "g64" in name:
            cfg["group_size"]="64"
        if rate.endswith("+"):
            cfg["notes"]="Printed plus adds 0.003 bpw for sign bits. +start stores a block start state. Proteus uses its discrete solver."
        rows.append((cfg,s))
table(6,"Table 1",cols,rows,notes="Rates include reported side information. × means no valid outputs. Compare means within model only.")
coverage("Full main-text Table 1. Includes task-specific and aggregate scores, explicit non-runs and invalid outputs. Later discussion and ablation figures not fully extracted.")
