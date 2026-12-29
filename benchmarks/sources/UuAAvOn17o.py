# ScaleQ-1.58. Paired numbers in the first table alternate by task.
tasks=[dict(benchmark=t,metric="accuracy",unit="%",direction="higher") for t in ("Math-500","GSM8K","Omni-MATH","HumanEval+","MBPP+")]
def fp(model="Qwen3-4B"):
    return dict(model=model,method="W16A16",weight_bits="16",activation_bits="16")
def run(model="Qwen3-4B",tokens="4M",**opts):
    return dict(model=model,method="ScaleQ-1.58",weight_bits="1.58",format="ternary",activation_bits="16",
                calibration=tokens+" tokens, AYOT self-generated reasoning on MetaMathQA and OpenCodeInstruct",**opts)
bitnet=(dict(model="BitNet b1.58 2B4T",method="BitNet b1.58",weight_bits="1.58",activation_bits="16",training="QAT from scratch, 4T tokens"),"43.40 58.38 - 38.40 37.03")
rows=[bitnet]
for name,(full,quant) in zip("Qwen3-1.7B Qwen3-4B Qwen3-8B Qwen3-14B Qwen3-32B Qwen3-30B-A3B DeepSeek-R1-Distill-Llama-70B Qwen3-235B-A22B".split(),[['90.80 84.08 27.76 76.22 53.97', '38.60 54.35 12.23 34.14 33.33'],
 ['96.80 88.10 34.64 85.37 61.90', '58.40 61.56 14.93 53.98 39.15'],
 ['96.80 88.85 34.67 87.20 63.49', '63.00 71.72 16.96 54.88 44.71'],
 ['97.20 91.35 37.78 86.59 64.29', '76.80 79.19 22.49 74.39 50.26'],
 ['96.80 93.63 44.08 87.20 66.93', '85.20 87.34 28.84 84.15 54.50'],
 ['97.60 94.84 41.10 86.59 62.96', '76.80 84.99 23.62 60.37 44.97'],
 ['96.60 93.03 44.26 88.41 61.90', '87.60 88.85 30.16 85.74 56.88'],
 ['98.60 96.28 45.51 89.02 69.31', '78.80 85.97 26.88 67.07 48.51']]):
    rows.extend([(fp(name),full),(run(name),quant)])
table(6,"Table 1",tasks,rows)
base=(fp(),"96.80 88.10 34.64 85.37 61.90")
table(7,"Table 2",tasks,[bitnet,base]+[(run(tokens=t),v) for t,v in zip("256K 512K 1M 2M 4M 8M 16M".split(),['20.90 15.84 7.90 27.44 30.95',
 '38.60 34.53 9.89 35.37 32.01',
 '47.60 46.50 12.74 45.73 34.66',
 '55.20 55.72 13.60 49.34 36.51',
 '58.40 61.56 14.93 53.98 39.15',
 '62.31 65.34 15.67 56.71 43.65',
 '66.20 70.96 16.80 58.45 47.35'])],protocol="Fixed epoch count in calibration token sweep")
table(7,"Table 3",tasks,[base]+[(run(tokens=t,training=i+" iterations"),v) for t,group in zip(["256K","2M"],[['20.90 15.84 7.90 27.44 30.95', '27.40 22.74 8.99 29.27 31.75', '31.20 26.54 9.71 30.49 32.54'],
 ['36.80 30.17 9.96 36.59 33.60', '48.40 36.77 11.88 44.51 34.92', '52.80 50.42 13.03 47.56 35.98']]) for i,v in zip(["2560","5120","10240"],group)])
table(7,"Table 4",tasks,[(dict(calibration="4M tokens, "+c),v) for c,v in zip(
    ["generic Wikitext2","generic C4","domain-specific","stronger LLM, CoT","AYOT self-generated CoT"],['0.00 2.65 0.43 0.00 0.00',
 '0.00 14.48 2.71 0.00 0.00',
 '24.20 28.65 5.04 17.88 11.38',
 '31.80 30.78 6.98 16.46 14.29',
 '58.40 61.56 14.93 53.98 39.15'])],
    model="Qwen3-4B",method="CAT-Q",weight_bits="1.58",activation_bits="16",format="ternary")
table(8,"Table 5",tasks,[(dict(run(),calibration=run()["calibration"]+extra+", sequence length "+length),v)
    for length,group in zip(["2048","4096"],[['58.40 61.56 14.93 53.98 39.15', '59.40 70.45 15.21 55.37 43.65'],
 ['68.60 62.33 18.11 64.63 42.06', '68.80 73.62 18.77 66.46 45.24']]) for extra,v in zip(["",", partial replacement by GSM8K and MBPP training data"],group)])
table(8,"Table 6",[dict(benchmark="ProofWriter",protocol=t) for t in ("Depth=1","Depth=2","Depth=3","Depth=5","Average")],[
    (fp(),"92.83 89.33 84.83 72.67 84.92"),(run(),"47.33 42.33 36.00 32.33 39.50"),
    (dict(run(),calibration="Mathematics, code and 256 ProofWriter training examples"),"91.33 85.83 80.00 71.67 82.21")],
    metric="accuracy",direction="higher")
rows=[(dict(method="CAT-Q",weight_bits="1.58",format="ternary"),"24.40 31.45 0.00 58.40 14.48 61.56 2.71 14.93 0.00 53.98 0.00 39.15")]
for w,group in zip("234",[['2.9e7 3.1e7 0.00 0.00 0.00 0.00 0.23 0.34 0.00 0.00 0.00 0.00',
  '1.5e2 8.2e2 0.00 0.00 1.06 1.74 0.32 0.36 0.00 0.00 0.00 0.00',
  '27.20 40.36 1.40 60.20 16.48 68.39 3.39 16.30 1.22 54.27 0.79 42.59'],
 ['26.76 28.70 76.00 86.60 74.83 77.10 22.40 23.01 68.90 73.17 53.70 57.41',
  '24.11 28.10 80.00 92.80 73.62 79.53 18.41 28.86 70.73 76.83 54.23 58.73',
  '22.40 28.13 81.60 95.00 75.28 80.82 23.31 31.07 74.39 81.71 57.41 59.52'],
 ['23.38 23.33 92.00 94.60 78.24 81.05 29.86 32.84 79.27 82.93 60.05 62.43',
  '21.95 22.62 91.80 94.80 78.08 81.80 28.81 33.19 78.65 82.32 60.85 62.16',
  '17.05 18.22 92.80 95.00 78.47 83.02 29.92 33.33 80.49 83.54 60.85 63.49']]):
    rows.extend((dict(method=m,weight_bits=w),v) for m,v in zip(["AWQ","GPTQ","SliderQuant"],group))
table(8,"Table 8",[dict(col,calibration=c) for col in [dict(benchmark="C4",metric="perplexity",direction="lower")]+tasks
    for c in ("Generic","AYOT")],rows,model="Qwen3-4B",activation_bits="16")
coverage("Tables 1–6 and 8. Table 7 calibration check marks lost their column positions in the archive. Other figures and narrative claims pending.")
