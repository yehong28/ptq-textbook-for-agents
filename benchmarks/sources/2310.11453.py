# BitNet. Table 2 is a reference energy model for individual arithmetic operations.
values=['4.41 1.28 12.46 3.03',
 '1.14 0.54 3.70 1.35',
 '0.02 0.04 0.08 0.13',
 '8.58 2.49 24.23 5.89',
 '2.23 1.05 7.20 2.62',
 '0.04 0.06 0.12 0.24',
 '20.09 5.83 56.73 13.80',
 '5.21 2.45 16.87 6.13',
 '0.06 0.14 0.20 0.53']
rows=[]
for i,s in enumerate(values):
    name,bits,fmt=[("Transformer","32","FP32"),("Transformer","16","FP16"),("BitNet","1","binary weights")][i%3]
    rows.append((dict(model=name+" "+["6.7B","13B","30B"][i//3],method=name,weight_bits=bits,format=fmt),s))
table(5,"Table 1",[dict(hardware=node+" process",metric=op+" estimated energy") for node in ("7nm","45nm") for op in ("MUL","ADD")],
      rows,benchmark="matrix multiplication",unit="J",direction="lower",protocol="Input length 512, energy model in §2.3")
ppl=dict(benchmark=None,split="validation",metric="perplexity",direction="lower")
def tasks(names,shots):
    return [ppl]+[dict(benchmark=b,shots=shots,metric="accuracy",direction="higher") for b in names.split()]
schemes=[("Random",None,None),("Transformer","16","16"),("Absmax","8","8"),("SmoothQuant","8","8"),("GPTQ","4","16"),
         ("Absmax","4","4"),("SmoothQuant","4","4"),("GPTQ","2","16"),("QuIP","2","16"),("Absmax","1","8"),("SmoothQuant","1","8"),("BitNet","1","8")]
table(9,"Table 3",tasks("Winograd Winogrande Hellaswag Storycloze Avg","0"),
      [(dict(method=m,model=None if m=="Random" else ("BitNet 6.7B" if m=="BitNet" else "Transformer 6.7B"),weight_bits=w,activation_bits=a),s)
       for (m,w,a),s in zip(schemes,['- 50.0 50.0 25.0 50.0 43.8',
 '15.19 66.7 54.3 42.9 67.4 57.8',
 '21.43 60.4 52.0 38.3 62.7 53.4',
 '15.67 65.3 53.1 40.9 67.6 56.7',
 '16.05 57.2 51.2 39.9 63.4 52.9',
 '4.8e4 55.8 50.9 25.0 53.1 46.2',
 '1.6e6 53.7 48.3 24.8 53.6 45.1',
 '1032 51.6 50.1 25.8 53.4 45.2',
 '70.43 56.1 51.2 30.3 58.4 49.0',
 '3.5e23 49.8 50.0 24.8 53.6 44.6',
 '3.3e21 50.5 49.5 24.6 53.1 44.4',
 '17.07 66.3 51.4 38.9 66.9 55.9'])])
ablation=[('BitNet', '20.34 33.2 52.1 60.7 63.2 52.3'),
 ('Elastic + Pre-LN', '24.05 29.6 52.9 56.8 61.3 50.2'),
 ('Absmax + Pre-LN', '22.11 31.6 50.0 61.8 61.6 51.3'),
 ('Absmax + BMT', '22.98 31.2 52.1 60.4 62.7 51.6'),
 ('BitNet', '20.34 33.5 50.4 62.1 63.8 52.5'),
 ('Elastic + Pre-LN', '24.05 29.9 51.7 57.5 61.1 50.1'),
 ('Absmax + Pre-LN', '22.11 31.4 51.9 63.9 61.6 52.2'),
 ('Absmax + BMT', '22.98 31.3 51.5 57.5 62.6 50.7')]
for shots,subset in [("0",ablation[:4]),("4",ablation[4:])]:
    table(10,"Table 4",tasks("Hellaswag Winogrande Winograd Storycloze Avg",shots),
          [(dict(method=m),s) for m,s in subset],model="BitNet",protocol=shots+"-shot panel",notes="Architecture ablation. Parameter count unspecified in Table 4.")
coverage("Tables 1, 3 and 4. Table 2 is an arithmetic primitive cost model. Plots and prose remain untranscribed.")
