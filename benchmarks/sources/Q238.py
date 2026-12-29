models=[
    (["Qwen2.5-Math","Qwen2.5-Math","Qwen2.5-Coder","Qwen2.5"],["DeepSeek-R1-Distill-Qwen","Qwen2.5-Math-Instruct","Qwen2.5-Coder-Instruct","Qwen2.5-VL-Instruct"]),
    (["Qwen2.5","LLaMA2","Qwen2.5-Coder","LLaMA2"],["DeepSeek-R1-Distill-Qwen","MetaMath","Qwen2.5-Coder-Instruct","LLAVA-V1.5"])]
for i,group in enumerate([[('Backbone', '1', '70.6 16.7 70.6 84.8 72.0 80.7 - - -'),
  ('Aligned', '1', '86.0 40.0 80.2 94.8 87.2 82.8 60.5 76.7 76.0'),
  ('Low-Rank', '1/16', '72.2 13.3 59.6 70.3 84.1 86.2 0.0 0.0 48.2'),
  ('BitDelta', '1/16', '1.4 0.0 71.2 84.0 83.5 83.9 0.0 0.3 40.5'),
  ('Delta-CoMe', '1/16', '82.4(1.11) 30.0(3.30) 74.8(0.35) 94.5(0.00) 85.0(0.96) 82.7(0.17) 49.4(1.65) 76.5(0.26) 71.9'),
  ('PRINMIX', '1/16', '82.7(0.83) 36.7(3.35) 77.7(1.03) 94.6(0.51) 85.6(0.35) 83.1(0.25) 52.4(2.30) 79.4(0.83) 74.0')],
 [('Backbone', '1', '76.4 3.3 1.8 4.3 78.7 84.7 - - -'),
  ('Aligned', '1', '87.4 40.0 22.6 71.0 90.2 85.4 63.3 72.8 66.6'),
  ('Low-Rank', '1/16', '57.2 6.7 15.8 64.0 86.6 88.6 57.0 71.4 55.9'),
  ('BitDelta', '1/16', '82.8 23.3 22.4 65.8 89.0 86.5 61.2 73.0 63.0'),
  ('Delta-CoMe', '1/16', '76.5(3.38) 24.5(6.93) 22.9(0.12) 70.2(0.56) 90.6(0.75) 86.5(0.70) 62.8(0.09) 72.3(0.20) 63.3'),
  ('PRINMIX', '1/16', '80.2(2.09) 31.1(3.81) 21.7(0.64) 71.2(0.26) 91.5(0.60) 86.9(0.12) 62.7(0.04) 72.1(0.18) 64.7')]]):
    for method,a,v in group:
        family=models[i][0 if method=="Backbone" else 1]
        suite="7B" if i==0 else "13–14B"
        cols=[dict(benchmark=t,model=family[j//2]+" ("+suite+" suite)") for j,t in enumerate("Math500 AIME2024 Math500 GSM8K Humaneval Mbpp GQA SQA".split())]
        for j,col in enumerate(cols):col["protocol"]="Greedy search, "+["reasoning","math","code","multimodal"][j//2]+" column"
        table(6,"Table "+str(i+2),cols+[dict(benchmark="AVG",model=suite+" suite")],[(dict(method=method),v)],
            metric="task score",direction="higher",notes="α="+a+". Parentheses denote SD over three runs for Delta-CoMe and PRINMIX. Model associations from Table 1.")
coverage("Tables 2 and 3. Model sizes follow the comparison panels as printed. Other tables and narrative claims pending.")
