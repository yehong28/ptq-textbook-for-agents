# Self-calibration. Std. deviations appear below the baseline of each number in the PDF.
models=["Gemma 2B","Phi-2 2.7B","OPT 6.7B","Mistral 7B","Llama 3.1 8B"]
task=dict(benchmark="ARC-e, ARC-c, BoolQ, HellaSwag, LAMBADA, OpenBookQA, PIQA, RTE, StoryCloze, WinoGrande",shots="0",
          metric="average accuracy",direction="higher",unit="%")
table(5,"Table 2",[dict(model=m) for m in models],[(dict(method="uncompressed"),'60.7 65.8 57.4 67.4 67.8')],**task)
data=['59.5 0.2 65.4 0.2 57.6 0.1 67.1 0.0 66.9 0.2',
 '59.5 0.2 65.4 0.2 57.5 0.1 67.1 0.1 67.1 0.1',
 '59.3 0.2 64.5 0.2 56.6 0.3 66.5 0.1 66.0 0.3',
 '59.8 0.2 65.3 0.2 57.6 0.1 67.0 0.2 66.9 0.3',
 '59.8 0.4 65.4 0.2 57.6 0.1 67.0 0.2 66.6 0.3',
 '58.7 0.4 64.7 0.3 56.8 0.2 66.8 0.3 66.9 0.3',
 '58.6 0.3 64.6 0.2 56.9 0.1 66.9 0.3 66.6 0.3',
 '57.9 0.3 64.3 0.2 56.6 0.3 66.0 0.1 65.7 0.1',
 '58.5 0.3 64.3 0.1 56.8 0.1 66.6 0.2 66.9 0.1',
 '59.9 0.3 65.0 0.3 56.9 0.2 65.9 0.2 66.1 0.3',
 '49.7 0.8 54.3 0.3 52.8 0.2 57.3 0.3 54.8 0.3',
 '48.3 0.2 53.3 0.5 51.6 0.2 55.5 0.3 52.6 0.4',
 '43.4 0.3 50.1 0.2 47.7 0.2 53.0 0.4 47.3 0.4',
 '47.7 0.3 52.3 0.2 50.9 0.2 55.1 0.3 50.9 0.3',
 '50.8 0.2 56.4 0.3 52.7 0.3 56.8 0.3 53.8 0.4',
 '44.2 0.2 50.4 0.4 50.6 0.2 53.7 0.3 49.0 0.3',
 '44.8 0.4 49.9 0.2 49.2 0.2 53.4 0.2 49.2 0.1',
 '42.1 0.4 47.0 0.3 43.2 0.1 48.4 0.2 44.7 0.3',
 '44.5 0.2 49.4 0.4 48.7 0.2 52.7 0.2 47.7 0.2',
 '45.2 0.3 51.5 0.7 50.7 0.2 53.5 0.1 49.1 0.1']
for i,tokens in enumerate(data):
    name=["AWQ","GPTQ","SparseGPT","Wanda"][i//5]
    dataset=["C4","WikiText","Vocabulary","Cosmopedia","Self-calibration (Ours), standard sampling"][i%5]
    cols=[dict(model=m,notes="Printed standard deviation "+std) for m,std in zip(models,tokens.split()[1::2])]
    table(5,"Table 2",cols,[(dict(method=name),tokens.split()[::2])],calibration=dataset+", 128 examples × 2048 tokens, five sets",
          weight_bits="4" if i<10 else None,protocol="Weight-only" if i<10 else "2:4 semi-structured pruning baseline",**task)
coverage("All model and calibration rows in Table 2, including the per-cell standard deviations and the two pruning baselines. Table 4 measures the calibration text itself. Figure curves not digitized.")
