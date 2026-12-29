# QSpec
table(3,"Table 1",[
    dict(benchmark="WikiText-2",metric="PPL",direction="lower"),
    dict(benchmark="PIQA",shots="10",metric="EM",direction="higher"),
    dict(benchmark="MBPP",shots="0",metric="EM",direction="higher"),
    dict(benchmark="GSM8K",shots="8",metric="EM",direction="higher")
],[
    (dict(method="FP16",weight_bits="16",activation_bits="16"),"7.73 78.6 42.0 79.0"),
    (dict(method="Atom",weight_bits="4",activation_bits="16",notes="Reported changes +0.15%, -1.40%, -1.19%, -7.09% in column order."),"7.87 77.5 41.5 73.4"),
    (dict(method="Atom",weight_bits="4",activation_bits="4",notes="Reported changes +0.85%, -3.81%, -27.38%, -31.39% in column order."),"8.58 75.6 30.5 54.2")
],model="Llama-3-8B-Instruct")
cols=[dict(benchmark="WikiText-2",metric="PPL",direction="lower")]+[
    dict(benchmark=b,metric="Pass@1" if b in ("MBPP","HumanEval") else "EM",unit="%",direction="higher")
    for b in ("PIQA","WinoGrande","GSM8K","MATH","MBPP","HumanEval")]
for impl,other in [
    ("Atom",["7.87 74.8 62.0 73.4 24.3 42.0 52.4","7.87 75.0 62.0 73.4 24.3 40.5 52.4","8.6 65.8 56.2 54.7 15.5 33.0 31.7"]),
    ("QuaRot",["8.58 74.2 59.4 70.5 24.7 40.0 45.7","8.58 74.4 59.2 71.0 24.7 40.5 47.6","10.2 62.6 53.8 42.0 12.3 28.5 28.0"])
]:
    table(7,"Table 3",cols,[
        (dict(method="W16A16",weight_bits="16",activation_bits="16"),"7.73 76.8 61.4 76.2 24.9 42.5 53.0"),
        (dict(method=impl,weight_bits="4",activation_bits="16",group_size="128"),other[0]),
        (dict(method="QSpec",weight_bits="4",mixed_precision="W4A4 draft, W4A16 verification",group_size="128"),other[1]),
        (dict(method=impl,weight_bits="4",activation_bits="4",group_size="128"),other[2])
    ],model=None,protocol=impl+" panel",notes="No model name in this table. The model in Table 1 is not assumed here.")
tasks=["GSM8K","MATH","MBPP","HumanEval","ShareGPT","LMsys-1k"]
for model,(base,quant,averages) in zip(["Llama3.2-3b","Llama2-7b","Llama3-8b-instruct","Llama2-13b"],[(['326.1 360.2 429.0 392.4 434.7 401.7', '529.1 653.8 820.3 673.2 882.2 772.9', '679.2 906.8 1261.4 848.4 1439.3 1103.6'],
  ['501.5 1.54 537.2 1.49 640.4 1.49 593.1 1.51 646.6. 1.49 592.7 1.48 1.50',
   '731.9 1.38 837.8 1.28 863.2 1.17 875.9 1.30 1081.4 1.23 945.0 1.22 1.24',
   '950.3 1.40 1175.8 1.30 1371.0 1.09 1052.3 1.24 1645.9 1.14 1347.6 1.22 1.23'],
  '1.44 1.36 1.25 1.35 1.29 1.31 1.33'),
 (['126.8 144.1 165.0 170.4 177.1 157.0', '213.1 267.2 314.9 344.6 358.6 300.8', '257.6 347.1 409.7 478.9 509.1 402.0'],
  ['203.7 1.61 239.9 1.66 234.8 1.42 281.5 1.65 274.4 1.55 241.4 1.54 1.57',
   '312.3 1.47 377.6 1.41 380.1 1.21 459.6 1.33 455.2 1.27 379.5 1.26 1.33',
   '496.2 1.54 488.5 1.41 473.4 1.16 620.2 1.30 633.1 1.24 498.3 1.24 1.31'],
  '1.54 1.50 1.26 1.43 1.35 1.35 1.40'),
 (['121.8 131.2 155.2 153.4 163.8 152.4', '210.3 247.0 300.7 293.5 365.6 311.2', '277.1 355.3 425.1 398.7 619.1 486.5'],
  ['191.7 1.57 200.4 1.53 214.4 1.38 230.1 1.50 241.0 1.47 220.6 1.45 1.48',
   '294.2 1.40 333.4 1.35 334.1 1.11 373.0 1.27 431.7 1.18 373.4 1.20 1.25',
   '368.8 1.33 447.5 1.26 478.1 1.12 484.2 1.21 687.3 1.11 564.1 1.16 1.20'],
  '1.43 1.38 1.21 1.33 1.25 1.27 1.31'),
 (['74.0 85.1 103.7 100.5 104.1 92.3', '128.6 163.0 185.8 177.7 222.8 173.1', '195.1 206.9 323.7 327.8 330.1 241.6'],
  ['127.8 1.73 148.6 1.75 173.4 1.67 180.8 1.80 173.5 1.68 150.2 1.63 1.71',
   '194.7 1.51 235.4 1.44 285.9 1.54 292.5 1.65 288.7 1.30 222.9 1.29 1.45',
   '247.1 1.27 307.4 1.49 399.9 1.24 435.3 1.33 407.1 1.23 323.3 1.34 1.31'],
  '1.50 1.56 1.48 1.59 1.40 1.42 1.49')]):
    common=dict(model=model,weight_bits="4",group_size="128",hardware="Node with four NVIDIA A100 (40GB each), CUDA 12.5",
        direction="higher",notes="Atom, shape-specific modifications. QSpec uses 3 draft tokens. Latency uses replay of simulated execution traces. Printed ratios kept even where inconsistent.")
    b=["8","16","32"]
    table(8,"Table 4",[dict(benchmark=t) for t in tasks],[(dict(protocol="Batch "+n),v) for n,v in zip(b,base)],
          method="Atom W4A16",activation_bits="16",metric="Token generation throughput",unit="token/s",**common)
    common.update(method="QSpec",mixed_precision="W4A4 draft, W4A16 verification")
    table(8,"Table 4",[dict(benchmark=t,metric=m,unit=u) for t in tasks for m,u in
        [("Token generation throughput","token/s"),("Speedup","×")]]+[dict(benchmark="Avg.",metric="Speedup",unit="×")],
        [(dict(protocol="Batch "+n),v) for n,v in zip(b,quant)],**common)
    table(8,"Table 4",[dict(benchmark=t) for t in tasks+["Avg."]],[(dict(protocol="Average across batch sizes"),averages)],
        metric="Speedup",unit="×",**common)
coverage("Tables 1, 3 and 4. Preserve the stray second point in 646.6. and discrepant speedups. Table 3 degradation ratios, other figures, ablations and appendix excluded.")
