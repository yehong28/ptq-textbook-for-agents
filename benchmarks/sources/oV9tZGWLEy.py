models=["Phi-4-mini","Llama-3.1-8B","Qwen3-30B-A3B"]
for model,group in zip(models,[["1.0 1.9","9.0 10.0","2.2","53.8"],["2.0 4.0","18.8 20.8","5.0","112.4"],["7.6 15.3","71.5 79.1","17.0","427.0"]]):
    for method,v in zip(["PTQ","PTQ+RFT","GSQ","Full QAT"],group):
        bits=["2","4"] if method.startswith("PTQ") else ["2"] if method=="GSQ" else [None]
        table(5,"Table 1",[dict(weight_bits=b) for b in bits],[(dict(method=method),v)],model=model,
            benchmark="persistent state",metric="estimated memory",unit="GB",hardware="H100 80GB",direction="lower",
            notes="Excludes activations, temporary buffers and communication workspaces. Qwen GSQ is aggregate over four devices.")
table(5,"Table 1",[dict(model=m) for m in models],[(dict(method=m),v) for m,v in
    [("PTQ","1 1 1"),("PTQ+RFT","1 1 1"),("GSQ","1 1 4"),("Full QAT","1 2 6")]],benchmark="persistent state",
    metric="estimated H100 count",unit="GPUs",hardware="H100 80GB",direction="lower",notes="PTQ counts shared between 2 and 4 bits. The authors caution that 79.1 GB requires extra capacity at runtime.")
qa=dict(benchmark="AvgQA",metric="mean task score",direction="higher",protocol="5-shot MMLU, WinoGrande, ARC-Easy, ARC-Challenge, HellaSwag, LAMBADA, PIQA")
gen=dict(benchmark="AvgGen",metric="mean task score",direction="higher",protocol="5-shot GSM8K and HumanEval pass@1")
fp=dict(method="BF16",weight_bits="16",format="BF16")
ya=dict(method="YAQA",weight_bits="2",format="vector")
table(7,"Table 2",[qa,gen],[(dict(model=m),v) for m,v in zip(models,["71.0 73.2","73.1 42.9","72.6 61.8"])],**fp)
for j,group in enumerate([['71.0 52.6 53.0 57.3 53.9 63.3',
  '73.1 57.0 60.3 60.5 59.8 65.7',
  '72.6 29.4 55.9 71.2 68.7 66.7',
  '68.3 29.6 49.1 65.5 65.2 64.0'],
 ['73.2 21.6 18.4 27.0 11.1 37.4',
  '42.9 20.0 16.2 17.9 16.1 26.6',
  '61.8 0.0 45.7 61.2 58.9 62.4',
  '32.4 0.0 0.9 21.6 21.4 20.6']]):
    table(7,"Table 3("+("a" if j==0 else "b")+")",[fp,dict(method="GSQ",weight_bits="2",format="scalar",training="Layer-wise discrete optimization"),
         dict(method="BitDistiller",weight_bits="2",training="Full-model QAT with self-distillation"),
         dict(method="AQLM",weight_bits="2",format="vector",calibration="Fixed 50/50 reasoning/web"),
         dict(method="VPTQ",weight_bits="2",format="vector",calibration="Best per metric"),dict(ya,calibration="Best per metric")],
         [(dict(model=m),v) for m,v in zip(["Phi-4-mini","Llama-3.1-8B","Qwen3-MoE","OLMoE-1B-7B"],group)],**[qa,gen][j])
cols=[dict(t,model=m) for m in ["Phi-4-mini","Llama-3.1-8B","Qwen3-MoE"] for t in [qa,gen]]
table(8,"Table 4",cols,[(dict(calibration=c),v) for c,v in [
    ("Web","63.4 12.2 65.1 9.6 66.0 54.0"),("Reasoning","58.5 37.4 62.1 26.6 64.5 61.8"),("Code","55.9 18.7 60.8 22.6 62.8 48.9"),
    ("Reason+web (0.5/0.5)","62.6 24.7 65.7 17.8 66.7 56.5"),("Webreason (0.7/0.3)","63.0 27.7 65.5 15.1 65.8 56.2"),
    ("All-4 (0.25 × 4)","58.8 19.9 65.2 20.1 66.0 59.3"),("RWI442 (0.4/0.4/0.2)","59.5 17.1 62.7 12.2 66.5 62.4")]],**ya)
for m,recipes,group in zip(models,[["web","reasoning","reason web","webreason","rw64"],["webreason","all-4"],["web"]],[['71.0 81.9 64.6 56.6',
  '61.8 44.9 8.5 37.2',
  '63.8 40.5 19.5 27.4',
  '61.0 62.5 36.6 27.7',
  '63.7 51.6 26.8 36.0',
  '64.1 52.5 23.8 31.6',
  '63.8 57.7 28.7 34.2'],
 ['73.1 50.9 34.8 8.9', '65.7 22.1 13.4 7.4', '64.8 17.7 17.7 6.8', '64.6 17.1 23.2 8.7'],
 ['72.6 90.0 33.5 28.3', '66.0 73.7 33.5 24.4', '67.8 76.0 45.1 22.0']]):
    table(9,"Table 5",[qa,dict(benchmark="GSM8K",shots="5",metric="accuracy"),dict(benchmark="HumanEval",metric="pass@1"),
        dict(benchmark="IFEval",metric="prompt-strict accuracy")],
        list(zip([fp,dict(ya,training="No recovery")]+[dict(ya,training="Codebook-only recovery, BF16 teacher, forward KL, temperature 1, full logits, data "+c) for c in recipes],group)),
        direction="higher",model=m,notes="Per-model common base. Phi IFEval prose example differs from the printed rows.")
coverage("Tables 1 and 3–5. Only BF16 from Table 2 due to loss of winner superscripts in extracted text. Full-sweep deltas, remaining plots and inline results pending.")
