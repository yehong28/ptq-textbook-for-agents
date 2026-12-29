table(7,"Table 1",[dict(shots=n,benchmark="MMLU",split=d) for n in ["0","5"]
    for d in ["Hums.","STEM","Social","Other","Avg."]],[
    (dict(model=model,method=m,weight_bits=b),v) for model,m,b,v in [('LLaMA2-7b', 'Baseline', '16', '48.3 35.2 48.8 45.8 43.6 51.6 37.3 52.2 49.9 46.8'),
 ('LLaMA2-7b', 'GPTQ', '4', '40.4 33.7 45.9 42.2 39.9 50.5 36.9 50.5 47.5 45.1'),
 ('LLaMA2-7b', 'GPTQ', '3', '28.8 25.8 25.6 28.0 27.0 31.6 28.2 25.6 32.9 30.7'),
 ('LLaMA2-7b', 'GPTQ', '2', '23.8 23.7 22.5 23.8 23.5 24.3 23.0 23.9 26.1 24.2'),
 ('LLaMA2-7b', 'QA-LoRA', '4', '49.7 37.5 51.4 47.8 45.7 49.8 36.8 49.8 47.8 45.1'),
 ('LLaMA2-7b', 'QA-LoRA', '3', '43.3 33.7 44.8 42.9 40.5 40.2 34.8 44.1 40.8 39.5'),
 ('LLaMA2-7b', 'QA-LoRA', '2', '32.6 27.2 35.6 33.2 31.7 27.2 26.9 29.0 30.5 28.3'),
 ('LLaMA2-7b', 'LLM-QFA', '4', '50.3 37.4 49.8 46.8 45.2 48.4 35.6 48.1 46.9 44.0'),
 ('LLaMA2-7b', 'LLM-QFA', '3', '42.3 34.4 48.1 42.9 41.2 41.4 33.3 46.2 41.2 39.8'),
 ('LLaMA2-7b', 'LLM-QFA', '2', '33.7 28.7 36.3 32.9 32.5 28.8 28.2 32.5 30.5 29.8'),
 ('LLaMA2-13b', 'Baseline', '16', '56.9 42.4 61.0 55.6 52.8 62.9 44.4 63.9 56.7 55.7'),
 ('LLaMA2-13b', 'GPTQ', '4', '55.3 41.6 58.1 53.3 51.1 61.3 43.3 62.5 57.2 54.9'),
 ('LLaMA2-13b', 'GPTQ', '3', '42.0 31.8 43.6 41.3 39.0 41.4 36.5 46.7 43.7 41.5'),
 ('LLaMA2-13b', 'GPTQ', '2', '25.0 22.4 22.3 24.4 23.5 23.8 23.4 22.6 24.9 23.7'),
 ('LLaMA2-13b', 'QA-LoRA', '4', '56.9 41.5 60.4 54.9 52.3 59.6 42.7 62.2 57.4 54.2'),
 ('LLaMA2-13b', 'QA-LoRA', '3', '54.0 40.0 57.1 52.5 49.9 56.8 41.9 59.0 53.5 51.7'),
 ('LLaMA2-13b', 'QA-LoRA', '2', '32.6 28.9 31.4 35.3 31.8 30.3 28.2 34.4 36.5 32.0'),
 ('LLaMA2-13b', 'LLM-QFA', '4', '57.4 41.3 60.4 55.8 52.5 59.1 42.1 61.1 56.2 53.4'),
 ('LLaMA2-13b', 'LLM-QFA', '3', '56.3 40.3 58.8 54.6 51.3 56.7 40.6 59.9 54.5 51.8'),
 ('LLaMA2-13b', 'LLM-QFA', '2', '34.5 30.3 33.0 37.3 33.5 32.2 28.5 36.0 37.2 33.1')]
],metric="Accuracy",unit="%",direction="higher",notes="Bits indicate the table's resource constraint. The mixed-precision configuration can vary across layers.")
table(7,"Table 1",[dict(shots="0"),dict(shots="5")],[
    (dict(model=model,method=m),v) for model,m,v in [('LLaMA2-7b', 'GPTQ', '30.1 33.3'),
 ('LLaMA2-7b', 'QA-LoRA', '39.3 37.6'),
 ('LLaMA2-7b', 'LLM-QFA', '39.6 37.9'),
 ('LLaMA2-13b', 'GPTQ', '37.9 40.0'),
 ('LLaMA2-13b', 'QA-LoRA', '44.7 46.0'),
 ('LLaMA2-13b', 'LLM-QFA', '45.8 46.1')]
],benchmark="MMLU",metric="Average accuracy across 2, 3 and 4 bit constraints",unit="%",direction="higher")
rows=[]
for model,block in zip(["LLaMA2-7B","LLaMA2-13B","Mistral-7B"],[['52.0 78.2 80.1 74.1 81.1 79.3 45.2 73.0',
  '50.8 77.0 79.5 73.8 80.2 74.1 43.4 71.3',
  '55.5 79.0 80.0 73.3 79.6 75.9 46.4 72.4',
  '53.8 76.8 79.3 73.5 78.1 77.4 49.0 72.4',
  '30.1 49.9 68.3 59.3 55.5 44.3 35.0 52.1',
  '47.8 72.4 75.0 68.4 73.6 72.0 44.8 67.7',
  '49.1 72.3 76.7 69.0 73.8 72.8 43.4 68.0',
  '25.8 26.2 51.1 50.6 26.0 41.7 25.0 36.8',
  '40.4 65.6 73.6 62.0 66.0 65.9 37.2 61.7',
  '43.1 64.8 73.2 62.2 67.0 64.3 38.8 61.7'],
 ['57.5 81.7 81.7 76.0 84.4 83.2 48.2 75.9',
  '56.5 81.1 80.9 75.6 83.3 81.7 47.4 75.0',
  '58.0 79.2 81.3 74.0 83.3 83.8 49.4 75.2',
  '56.0 79.6 82.0 73.2 83.5 83.2 51.0 75.4',
  '47.8 68.6 77.7 67.9 77.1 71.9 42.8 67.7',
  '53.5 67.0 79.4 66.7 80.1 76.3 41.8 68.5',
  '53.7 75.1 79.7 70.3 80.5 78.4 48.0 72.0',
  '27.8 25.8 50.2 50.2 26.6 37.8 23.4 35.7',
  '49.1 70.8 76.6 66.4 76.1 74.1 44.8 68.1',
  '49.2 70.9 77.0 67.2 76.3 74.3 44.6 68.4'],
 ['64.3 84.1 84.4 78.9 84.9 86.0 50.6 78.1',
  '62.3 78.2 80.3 78.8 83.9 85.1 49.6 76.0',
  '57.8 79.7 83.1 76.3 83.3 85.2 48.6 76.0',
  '58.3 78.7 83.3 76.1 83.2 86.0 49.2 76.1',
  '56.7 74.5 78.5 73.0 81.5 84.7 48.4 73.4',
  '57.1 77.0 80.6 74.0 80.7 84.5 47.8 74.1',
  '58.1 76.1 81.2 74.4 82.2 84.6 49.0 74.6',
  '24.4 40.5 64.2 49.7 38.8 61.1 24.8 46.5',
  '30.0 47.5 66.3 53.1 52.5 63.4 30.0 52.1',
  '37.3 52.5 69.4 60.0 63.8 66.2 30.2 57.0']]):
    for i,v in enumerate(block):
        rows.append((dict(model=model,method="Baseline" if i==0 else ["GPTQ","QA-LoRA","LLM-QFA"][(i-1)%3],
            weight_bits=("16" if model!="Mistral-7B" else None) if i==0 else ["4","3","2"][(i-1)//3]),v))
table(8,"Table 2",[dict(benchmark=b,split="Eval" if b=="ARC-C" else "Test") for b in
    ["ARC-C","HellaSwag","PIQA","WinoGrande","ARC-e","BoolQ","OBQA","Avg."]],rows,
    metric="Accuracy",unit="%",direction="higher",shots="5",
    notes="Mixed precision searched on ARC-C. Bits indicate the resource constraint. Mistral-7B baseline has a slash in the bit column.")
coverage("Tables 1 and 2, pp. 7–8. Averages remain separate. Figure curves and any remaining experiments excluded.")
