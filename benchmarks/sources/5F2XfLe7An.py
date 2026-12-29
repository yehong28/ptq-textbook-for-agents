dense=["Qwen3-1.7B","Qwen3-14B","Qwen3-32B"]
moe=["DeepSeek-V2.5-236B","Qwen3-235B-A22B"]
def panel(page,i,models,groups):
    cols=[dict(c,model=m) for m in models for c in [dict(benchmark="Model memory",metric="actual memory usage",unit="GB"),
        dict(benchmark="WikiText2",metric="perplexity"),dict(benchmark="C4",metric="perplexity")]]
    rows=[(dict(method="Original",format="BF16",weight_bits="16"),"3.44 16.67 19.21 29.54 8.64 12.01 65.52 7.60 10.77" if models==dense else "471.56 5.36 8.15 470.19 5.37 9.30")]
    for bits,methods,values in groups:
        for method,v in zip(methods,values):
            fmt="FP4" if "(FP4)" in method else "NF4" if "(NF4)" in method else "non-uniform" if "HIGGS" in method else "uniform" if i==1 or "uniform" in method else None
            c="AWQ calibration, 8-bit scale and zero" if method=="A-SINQ" else "Calibrated" if i==5 and method!="SINQ" else "Calibration-free"
            rows.append((dict(method=method,weight_bits=bits,format=fmt,group_size="64",calibration=c,training="Weight-only PTQ"),v))
    table(page,"Table "+str(i),cols,rows,direction="lower",notes="Default group size 64 and batch size 8. Memory is as reported, including overhead.")
panel(6,1,dense,[(w,["RTN","Hadamard + RTN","HQQ","SINQ"],v) for w,v in zip(["3","4"],[['1.28 32.43 31.10 9.23 10.50 14.88 17.61 30.78 35.83',
  '1.28 32.40 31.07 9.23 10.60 15.10 17.61 11.26 14.83',
  '1.28 32.10 30.54 9.23 10.73 14.39 17.62 9.09 12.58',
  '1.28 22.39 24.88 9.25 9.33 12.90 17.61 8.79 11.83'],
 ['1.42 18.74 20.81 10.54 8.95 12.50 20.78 8.92 12.80',
  '1.42 19.10 20.70 10.54 8.85 12.35 20.78 8.28 11.60',
  '1.42 18.96 22.10 10.54 8.78 12.36 20.78 8.62 12.20',
  '1.42 17.14 19.83 10.56 8.76 12.21 20.73 7.74 10.96']])])
a,b=[['8.44 10.93 5.34 16.21 9.34 7.73', '8.60 7.99 7.02 14.28 12.60 22.84', '10.68 7.94 10.97 10.82 10.07 17.08'],
 ['2.92 2.36 4.35 4.88 3.49 12.32',
  '4.21 4.57 3.37 5.17 4.69 3.73',
  '2.66 5.71 4.89 4.65 4.11 4.01',
  '3.63 3.10 6.72 4.13 3.46 5.83',
  '2.81 5.55 4.70 5.55 4.18 2.52']]
panel(7,3,moe,[("3",["RTN","HQQ","SINQ"],a),("4",["RTN","BnB (FP4)","BnB (NF4)","HQQ","SINQ"],b)])
panel(8,4,dense,[("4",["BnB (FP4)","BnB (NF4)","HIGGS (non-uniform)","SINQ (NF4)","SINQ (uniform)"],['1.42 24.05 23.44 10.59 8.88 12.54 20.67 11.93 16.90',
 '1.42 18.00 20.43 10.59 8.89 12.27 20.67 7.94 11.21',
 '1.51 23.98 25.27 10.28 9.13 12.56 19.88 8.02 11.24',
 '1.42 16.94 19.83 10.56 8.72 12.13 20.73 7.83 10.97',
 '1.42 17.14 19.83 10.56 8.76 12.21 20.73 7.74 10.96'])])
a,b=[['1.26 32.21 31.05 9.28 9.54 13.03 17.70 9.03 12.38',
  '1.26 24.70 25.37 9.28 9.61 12.92 17.70 8.51 11.63',
  '1.26 22.30 24.00 8.90 9.31 12.71 16.68 8.45 11.54',
  '1.28 22.39 24.88 9.25 9.33 12.90 17.61 8.79 11.83'],
 ['1.38 19.70 21.51 10.24 8.81 12.22 19.99 7.80 10.99',
  '1.38 18.12 20.38 10.24 8.81 12.19 19.99 7.78 10.95',
  '1.38 16.90 19.95 10.25 8.78 12.24 20.00 7.79 10.96',
  '1.38 16.67 19.73 10.21 8.71 12.13 19.83 7.78 10.93',
  '1.42 17.14 19.83 10.58 8.76 12.21 20.73 7.74 10.96']]
panel(8,5,dense,[("3",["GPTQ","Hadamard + GPTQ","A-SINQ","SINQ"],a),("4",["GPTQ","Hadamard + GPTQ","AWQ","A-SINQ","SINQ"],b)])
table(9,"Table 6",[dict(method="HQQ gemlite",metric="matmul latency",unit="ms"),
    dict(method="SINQ gemlite with scaling",metric="matmul latency",unit="ms"),
    dict(method="SINQ naive scaling",metric="overhead",unit="%")],[
    (dict(protocol="Batch "+b+", input dimension "+d),v) for b,d,v in [("1","1024","0.0446 0.0454 1.8%"),("1","2048","0.0448 0.0455 1.5%"),
    ("64","1024","0.0472 0.0476 0.8%"),("64","2048","0.0479 0.0483 0.9%")]],model=None,benchmark="Linear layer",weight_bits="4",activation_bits="16",direction="lower")
coverage("Tables 1, 3–6. Table 4 transposed using the separate memory and Wiki2/C4 blocks, including repeated uniform values. Flip rates, figures and inline timing claims pending.")
