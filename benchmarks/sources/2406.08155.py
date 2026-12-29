# QuantMoE-Bench. These are task results, not evaluations of the proxy scorer alone.
panels=[[('GPTQ', '3', '73.56 93.00 44.80 75.31 79.11 58.37 70.69'),
  ('GPTQ', '2', '49.33 63.00 25.40 28.18 52.99 24.29 40.53'),
  ('+Attn', '2.06', '54.14 65.00 26.80 44.87 57.78 27.38 46.00'),
  ('+Attn+Freq', '3.27', '73.09 92.00 44.80 77.03 78.29 63.05 71.38'),
  ('+Attn+Freq+FirstL', '3.51', '73.32 95.00 44.00 80.06 79.71 64.89 72.83'),
  ('+Attn+LinearOSP', '3.12', '72.85 92.00 43.40 78.14 78.40 62.92 71.29'),
  ('+Attn+LayerISP', '3.35', '71.19 93.00 44.00 77.03 78.29 63.15 71.11'),
  ('GPTQ', '3', '67.87 87.00 40.40 72.92 78.50 39.12 64.30'),
  ('GPTQ', '2', '53.27 76.00 30.20 45.32 66.53 25.28 49.43'),
  ('+Attn', '2.06', '61.72 83.00 34.00 61.93 73.45 26.53 56.77'),
  ('+Attn+Shared', '2.12', '65.67 85.00 39.20 67.84 76.28 35.28 61.55'),
  ('+Attn+Shared+Freq', '3.00', '68.82 88.00 42.00 73.32 77.31 41.51 65.16'),
  ('+Attn+Shared+Freq+FirstL', '3.06', '68.35 88.00 42.60 73.85 77.69 41.58 65.35'),
  ('+Attn+Shared+LinearOSP', '3.06', '67.32 88.00 41.60 72.45 77.48 41.64 64.84'),
  ('+Attn+Shared+LayerISP', '3.06', '69.30 87.00 42.00 73.56 77.86 41.86 65.27')],
 [('Random 2', '2.54', '58.59±2.57 68.00±11.27 33.00±1.78 46.60±18.21 60.14±9.32 28.26±4.64 49.10±7.73'),
  ('Frequent 2', '2.54', '58.33 76.00 32.00 56.62 66.21 36.01 54.20'),
  ('Random 4', '3.03', '67.77±0.36 86.33±3.51 38.47±0.31 67.48±0.52 73.99±0.52 48.13±2.57 63.70±0.49'),
  ('Frequent 4', '3.03', '68.82 86.00 38.80 67.68 72.20 49.42 63.82'),
  ('Random 10', '2.53', '67.28±0.04 88.50±1.50 38.40±0.80 70.99±0.50 76.74±0.84 35.23±0.09 62.86±0.60'),
  ('Frequent 10', '2.53', '66.46 87.00 39.60 70.31 76.71 37.84 62.99'),
  ('Random 15', '2.68', '67.25±0.47 84.50±2.50 40.00±0.60 71.79±0.43 76.85±0.08 35.71±0.82 62.68±0.71'),
  ('Frequent 15', '2.68', '67.17 88.00 39.00 71.09 76.93 40.59 63.80'),
  ('Random 20', '2.83', '67.25±0.47 84.50±2.50 40.00±0.60 71.79±0.43 76.85±0.08 35.71±0.82 62.68±0.71'),
  ('Frequent 20', '2.83', '67.25 86.00 40.40 72.06 77.58 40.78 64.01'),
  ('Random 25', '2.97', '67.72±0.24 89.00±1.00 40.70±0.10 71.98±0.19 77.04±0.05 36.54±1.55 63.83±0.04'),
  ('Frequent 25', '2.97', '67.72 90.00 39.20 72.83 77.15 41.06 64.66')],
 [('First 4', '2.30', '57.85 72.00 32.80 52.80 61.59 29.65 51.12'),
  ('Last 4', '2.30', '53.75 60.00 27.80 46.25 58.87 26.56 45.54'),
  ('First 8', '2.54', '62.11 85.00 35.80 62.72 67.74 35.61 58.16'),
  ('Last 8', '2.54', '52.09 69.00 29.60 47.87 59.58 26.03 47.36'),
  ('First 4', '2.29', '65.27 85.00 38.40 64.42 72.74 28.88 59.12'),
  ('Last 4', '2.29', '62.90 83.00 36.00 64.41 74.65 27.38 58.06'),
  ('First 8', '2.63', '64.09 86.00 38.75 67.84 75.35 30.12 60.36'),
  ('Last 8', '2.63', '62.83 83.00 37.80 65.94 75.73 31.00 59.38')],
 [('Random 25%', '2.54', '60.74±0.63 78.67±4.62 34.07±1.63 57.36±0.53 68.19±0.74 32.49±1.60 55.25±0.95'),
  ('Ours top-25%', '2.54', '62.19 83.00 35.80 57.04 68.23 30.95 56.20'),
  ('Random 25%', '2.54', '64.04±0.78 84.67±4.73 37.53±0.46 67.39±0.71 74.61±0.60 29.43±1.31 59.61±0.76'),
  ('Ours top-25%', '2.54', '66.14 85.00 38.80 71.65 76.82 36.19 62.43')],
 [('Random 4', '2.29', '61.09±0.78 83.00±0.00 37.20±0.85 64.88±0.30 74.21±0.08 27.82±0.46 58.03±0.13'),
  ('First 4', '2.29', '65.27 85.00 38.40 64.42 72.74 28.88 59.12'),
  ('Predicted 4', '2.29', '65.27 83.00 36.60 64.88 74.54 37.75 60.34'),
  ('Random 8', '2.63', '64.48±0.83 85.33±3.21 38.73±0.95 67.57±0.40 75.43±0.14 31.41±2.17 60.49±0.56'),
  ('First 8', '2.63', '64.09 86.00 38.75 67.84 75.35 30.12 60.36'),
  ('Predicted 8', '2.63', '65.35 86.00 38.00 68.77 75.35 30.01 60.58'),
  ('Random 12', '2.92', '64.64±0.89 83.50±0.71 39.60±2.83 69.51±0.56 75.98±0.42 32.57±0.30 60.97±0.62'),
  ('First 12', '2.92', '67.48 88.00 38.60 70.59 75.95 39.25 63.31'),
  ('Predicted 12', '2.92', '68.11 88.00 39.20 71.82 76.66 38.45 63.71')]]
cols=[dict(benchmark=x,shots="5" if x=="MMLU" else None if x=="Average" else "0") for x in "WinoGrande COPA OBQA HellaSwag PIQA MMLU Average".split()]
design=["Precision allocation strategy in method label","Expert frequency comparison","First or last k blocks",
        "25% of linear layers in MoE blocks","Block importance predictor"]
for n,block in enumerate(panels,1):
    rows=[]
    for i,(name,b,scores) in enumerate(block):
        model="Mixtral-8x7B" if i<[7,4,4,2,0][n-1] else "DeepSeek-MoE-16B-base"
        d=dict(model=model,method=name,effective_bits=b,protocol=design[n-1])
        if name=="GPTQ":
            d.update(weight_bits=b)
        elif n==1:
            d.update(mixed_precision=name,method="GPTQ "+name)
        else:
            desc="Attention and selected weights 4-bit, others 2-bit."
            if n==2 and model.startswith("DeepSeek"):
                desc+=" Shared experts at 8 bits."
            if n==3 and model.startswith("DeepSeek"):
                desc+=" First dense block at 4 bits."
            d.update(mixed_precision=desc)
        if name.startswith("Random"):
            d.update(notes="Mean ± standard deviation over three trials. The two DeepSeek random 15 and random 20 rows in Table 2 repeat the printed results." if n==2 else "Mean ± standard deviation over three trials.")
        rows.append((d,scores))
    table([5,6,6,8,8][n-1],"Table "+str(n),cols,rows,metric="task score",unit="%",direction="higher",
          evaluator="lm-evaluation-harness",hardware="8 NVIDIA H100s",calibration="512 random WikiText sequences × 4096 tokens")
coverage("All five main-text result tables including allocation controls, published averages and random-trial spreads. No recomputation of deltas. Figures and prose not exhaustively captured.")
