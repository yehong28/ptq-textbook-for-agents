# Fine-Grained Causal Dynamics Learning with Quantization for Improving Robustness in Reinforcement Learning
table(9,"Table 3",[dict(protocol=f"n = {n}") for n in [2,4,6]],[
    (dict(model="CDL",method="CDL"), "9.37±1.33 8.23±0.40 9.50±1.18"),
    (dict(model="NCD",method="NCD"), "10.95±1.63 9.11±0.63 10.32±0.93"),
    (dict(model="FCDL",method="FCDL (K = 2)"), "13.44±5.41 12.86±5.58 12.99±5.27"),
    (dict(model="FCDL",method="FCDL (K = 4)"), "15.73±4.13 16.50±3.40 12.40±2.81"),
    (dict(model="FCDL",method="FCDL (K = 8)"), "14.95±1.16 15.03±2.61 13.42±2.67"),
    (dict(model="FCDL",method="FCDL (K = 16)"), "15.27±2.53 14.73±1.68 13.62±2.56"),
    (dict(model="FCDL",method="FCDL (K = 32)"), "16.12±1.43 14.35±1.37 14.79±2.13"),
],benchmark="Chemical (full-fork)",metric="Downstream episode reward",direction="higher",notes="K varies the quantization degree of the causal dynamics model.")
coverage("Table 3 quantization degree ablation. Excludes broader tasks and prediction accuracy comparisons.")
