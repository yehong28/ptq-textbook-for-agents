# BitDistiller. Table 2 names g128 in the margin. Section 4.1 explicitly changes 3B to g64.
def config(name,bits,size="7B",data="Alpaca and WikiText-2 train"):
    if name=="BF16":
        return dict(method=name,weight_bits="16",format="BF16")
    out=dict(method=name,weight_bits=bits,group_size="64" if size=="3B" else "128")
    if name=="BitDistiller":
        out.update(training="QAT, self-distillation, "+data+", teacher output temperature 0.7, AdamW 8e-6",
                   format="asymmetric NF" if bits=="3" else "asymmetric INT")
    return out
ppl=dict(model="LLaMA-2-7B",benchmark="WikiText-2",metric="perplexity",direction="lower")
mmlu=dict(model="LLaMA-2-7B",benchmark="MMLU",shots="5",metric="accuracy",direction="higher")
general=[('BF16', '5.47 46.45 77.86 57.14 68.35 43.34 58.63'),
 ('RTN', '6.65 38.65 75.24 53.70 67.32 38.56 54.69'),
 ('GPTQ', '6.38 39.57 75.46 51.68 67.16 38.39 54.45'),
 ('AWQ', '6.71 39.68 76.27 55.14 67.56 40.61 55.85'),
 ('OmniQuant', '6.10 41.22 77.47 54.41 67.09 39.08 55.85'),
 ('LLM-QAT', '6.02 41.32 77.26 54.74 68.35 40.61 56.46'),
 ('BitDistiller', '5.97 43.65 76.99 55.38 68.35 41.21 57.12'),
 ('RTN', '3453 24.12 53.43 26.33 49.96 21.58 35.08'),
 ('GPTQ', 'NaN 23.12 49.51 25.04 49.57 22.69 33.99'),
 ('AWQ', '2.2e5 25.38 52.39 25.70 50.12 21.33 34.98'),
 ('OmniQuant', '12.84 25.42 58.92 29.20 50.83 19.45 36.76'),
 ('LLM-QAT', '9.30 23.62 70.08 43.79 61.64 29.09 45.64'),
 ('BitDistiller', '8.08 29.25 73.61 48.70 61.09 33.27 49.18')]
table(6,"Table 1",[ppl,mmlu]+[dict(benchmark=b) for b in ("PIQA","HellaSwag","WinoGrande","ARC-c","Avg")],
      [(config(name,"3" if i<=6 else "2"),values) for i,(name,values) in enumerate(general)],model="LLaMA-2-7B",metric="accuracy",direction="higher")
reasoning=[('BF16', '23.17 54.88 62.80 71.95 36.40 66.41 72.30'),
 ('RTN', '4.27 34.15 50.00 33.54 17.50 59.30 68.51'),
 ('GPTQ', '4.30 46.34 55.48 63.41 6.72 62.11 68.75'),
 ('AWQ', '16.46 45.73 53.04 67.07 21.87 62.34 68.67'),
 ('OmniQuant', '10.36 44.51 54.88 68.90 23.67 61.70 68.28'),
 ('LLM-QAT', '18.29 48.78 57.92 66.46 26.25 60.78 66.62'),
 ('BitDistiller', '20.73 53.66 63.41 69.51 32.50 64.38 69.69'),
 ('RTN', '0.0 0.0 0.0 0.61 0.0 0.0 7.89'),
 ('GPTQ', '0.0 0.0 1.83 3.65 0.0 0.0 11.43'),
 ('AWQ', '0.0 0.0 0.0 0.0 0.0 0.0 7.89'),
 ('OmniQuant', '0.0 0.0 20.12 26.83 0.0 0.0 9.45'),
 ('LLM-QAT', '0.0 14.63 15.21 29.27 6.56 23.13 36.64'),
 ('BitDistiller', '7.31 36.59 42.07 46.34 16.09 51.02 61.33')]
for j,(family,size,b,train) in enumerate([("WizardCoder",s,"HumanEval","Evol-Instruct-Code") for s in ["3B","7B","13B","34B"]]+[("MetaMath",s,"GSM8K","MetaMathQA") for s in ["3B","7B","13B"]]):
    table(7,"Table 2",[dict(model=family+"-"+size)],
          [(config(name,"3" if i<=6 else "2",size,train),[values.split()[j]]) for i,(name,values) in enumerate(reasoning)],
          benchmark=b,metric="reported task score",direction="higher",notes="3B variants fine-tuned from OpenLLaMA-3B with g64 per §4.1." if size=="3B" else None)
table(7,"Table 3",[dict(metric,protocol=stage) for metric in [ppl,mmlu] for stage in ["before training","after training"]],
      [(dict(method="BitDistiller ablation",format=fmt,weight_bits=b),scores) for b,fmt,scores in [
          ("3","NF-Sym","6.45 6.10 38.28 39.27"),("3","NF-Asym","6.30 6.01 41.53 42.61"),("3","NF-Asym + Clip-Asym","6.08 5.97 42.90 43.65"),
          ("2","INT-Sym","2.4e5 2.5e5 24.95 26.03"),("2","INT-Asym","3.4e2 16.94 24.12 24.82"),("2","INT-Asym + Clip-Asym","17.98 8.08 26.75 29.25")]],
      group_size="128")
table(8,"Table 4",[ppl,mmlu,dict(model="LLaMA-2-7B",benchmark="QA-avg"),dict(model="WizardCoder-7B",benchmark="HumanEval"),
       dict(model="MetaMath-7B",benchmark="GSM8K")],[
    (config("BF16","16"),"5.47 46.45 61.67 54.88 66.41"),(config("Quip","2"),"728.15 24.30 38.19 0.0 0.0"),
    (config("Quip#","2"),"8.97 30.90 52.40 12.96 60.00"),(dict(method="BitDistiller",weight_bits="2",group_size="128"),"8.08 29.25 54.17 36.58 51.02")],
    metric="reported task score",direction="higher",notes="Grouped as printed. HumanEval is 36.58 for BitDistiller here and 36.59 in Table 2.")
table(8,"Table 5",[ppl,mmlu],[(dict(training="13B teacher"),"8.12 28.27"),(dict(training="7B teacher"),"8.08 29.25")],
      method="BitDistiller",weight_bits="2",group_size="128")
table(8,"Table 6",[dict(metric=b+" time") for b in ["data generation","quantization initialization","QAT","total"]],
    [(dict(method="LLM-QAT",training="100K examples"),"270 0 10.64 280.64"),(dict(method="BitDistiller",training="2K examples"),"1.47 0.63 0.92 3.02")],
    hardware="1 NVIDIA A100 80G",model="WizardCoder-7B",unit="hours",direction="lower",benchmark="quantization")
coverage("All six main-text tables. Teacher ablations and training time kept distinct. Figures and prose not systematically transcribed.")
