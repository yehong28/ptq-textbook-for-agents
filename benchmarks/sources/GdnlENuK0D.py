# BiMoE. §5.1 and Table 2 identify the checkpoints and evaluation tasks.
models=[('OLMoE','OLMoE-1B-7B-0125'),('Qwen1.5-MoE','Qwen1.5-MoE-A2.7B'),
        ('DeepSeekV2-Lite','DeepSeek-V2-Lite'),('Qwen3-MoE','Qwen3-30B-A3B')]
rows=[]
for i,(method,bits,values) in enumerate([('Baseline', '16', '76.77 49.23 78.21 70.83 65.57 79.76 68.82 69.88 6.65'),
 ('GPTQ', '1', '26.85 25.68 25.91 0 0 49.51 50.51 25.49 65280.50'),
 ('GPTVQ', '1.125', '26.05 24.91 25.85 0 0 51.69 49.80 25.47 1777.93'),
 ('NoWag', '1.02', '26.98 25.17 26.25 0.04 0.02 52.12 51.85 26.06 38331.15'),
 ('BiLLM', '1.11', '44.19 24.91 37.40 18.53 14.13 59.58 51.46 35.74 20.32'),
 ('ARB-LLM', '1.11', '46.51 26.96 43.45 32.31 24.98 63.33 57.62 42.16 15.49'),
 ('BiMoE', '1.46', '61.03 33.36 51.79 47.12 29.85 67.46 58.64 49.89 14.37'),
 ('Baseline', '16', '69.15 44.45 77.23 71.40 64.49 80.36 68.75 67.98 7.22'),
 ('GPTQ', '1', '25.88 25.00 26.07 0 0 52.29 50.28 25.65 887514.69'),
 ('GPTVQ', '1.125', '24.16 26.96 25.83 0 0 51.09 50.36 25.49 NaN'),
 ('NoWag', '1.02', '26.18 26.11 25.75 0 0 51.09 47.28 25.20 64366.32'),
 ('BiLLM', '1.11', '37.63 23.55 34.76 6.62 10.73 58.32 50.99 31.80 26.99'),
 ('ARB-LLM', '1.11', '43.39 25.43 40.16 25.89 21.09 63.71 53.99 39.09 22.21'),
 ('BiMoE', '1.35', '54.08 29.35 48.67 50.18 38.40 70.08 59.75 50.07 14.86'),
 ('Baseline', '16', '74.03 46.16 73.55 68.37 61.36 79.27 67.64 67.20 6.31'),
 ('GPTQ', '1', '24.58 26.02 26.47 0 0 50.87 50.51 25.49 56325976'),
 ('GPTVQ', '1.125', '24.71 24.40 26.40 0 0 49.13 48.38 24.72 4805.14'),
 ('NoWag', '1.02', '26.51 24.53 26.88 0 0 49.86 47.96 25.11 20021.20'),
 ('BiLLM', '1.11', '39.44 23.81 36.39 16.61 19.10 60.12 52.96 35.49 22.43'),
 ('ARB-LLM', '1.11', '44.82 26.28 38.97 26.74 27.75 61.59 54.06 40.03 18.77'),
 ('BiMoE', '1.47', '45.41 25.34 42.98 35.98 28.62 64.91 55.25 42.64 15.83'),
 ('Baseline', '16', '78.96 55.97 77.64 64.86 63.26 80.47 69.53 70.10 8.70'),
 ('GPTQ', '1', '24.24 26.88 25.95 0 0 50.27 50.20 25.36 20167.24'),
 ('GPTVQ', '1.125', '25.08 22.70 25.04 0 0 49.51 49.57 24.56 NaN'),
 ('NoWag', '1.03', '26.22 24.23 26.14 0 0 51.03 50.43 25.44 778096.02'),
 ('BiLLM', '1.11', '32.45 23.55 35.35 17.19 14.56 55.17 52.80 33.01 52.78'),
 ('ARB-LLM', '1.11', '44.15 27.30 44.63 24.72 20.05 63.93 56.20 40.14 26.76'),
 ('BiMoE', '1.34', '66.04 43.17 58.54 52.01 45.55 71.82 65.90 57.58 12.80')]):
    model,checkpoint=models[i//7]
    rows.append((dict(model=model,checkpoint=checkpoint,method=method,effective_bits=bits),values))
table(8,"Table 3",[
    dict(benchmark=b,metric="Accuracy",direction="higher",shots="0") for b in
    ("ARC-Easy","ARC-Challenge","HellaSwag","LAMBADA-openai","LAMBADA-standard","PIQA","WinoGrande","Avg. 7")
]+[dict(benchmark="WikiText2",metric="Perplexity",direction="lower")],rows,
    notes="Effective bits refer to activated weights during inference. The caption gives a separate approximate global rate for BiMoE. NaN is printed.")
coverage("All Table 3 model blocks on p. 8. Tables 1, 4 and later ablations, plotted data and appendix results are outside this extraction.")
