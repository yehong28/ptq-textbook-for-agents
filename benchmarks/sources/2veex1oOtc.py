# MQuant
tasks=[dict(benchmark=b,split=s,metric="Score",direction="higher")
       for b,s in [("TextVQA","Val"),("DocVQA","Val"),("OCRBench",None),("MME",None)]]
cal="256 randomly selected samples from corresponding benchmark training sets (p. 7)"
rows=[]
for model,block in zip(["InternVL2-8B","Qwen-VL-Chat-9.6B","MiniCPM-V 2.6-8B","Qwen2-VL-7B","GLM-4V-9B"],[['77.65 90.97 794 2209',
  '52.02 59.04 542 1528',
  '59.88 59.75 544 1540',
  '73.34 84.07 715 2067',
  '77.49 90.27 785 2156',
  '40.06 31.58 302 1482',
  '46.48 31.21 310 1540',
  '49.10 33.62 361 1941',
  '76.62 88.42 725 2155'],
 ['61.40 60.36 493 1834',
  '0.45 0.03 189 625',
  '7.45 7.70 160 797',
  '45.32 42.44 286 940',
  '61.16 59.31 483 1691',
  '1.02 0.02 193 585',
  '8.59 4.28 188 921',
  '46.77 37.35 289 1091',
  '60.50 58.72 473 1713'],
 ['79.10 89.18 847 2248',
  '61.00 65.16 332 1300',
  '62.40 65.76 424 1510',
  '73.71 80.04 736 1850',
  '80.41 89.15 844 2244',
  '60.70 62.23 351 1404',
  '65.67 60.02 455 1491',
  '68.96 79.63 685 1734',
  '81.14 89.75 839 2189'],
 ['84.43 93.87 842 2319',
  '33.92 52.61 442 1298',
  '49.11 53.97 444 1500',
  '79.36 89.57 754 2045',
  '84.43 93.61 830 2269',
  '40.20 38.82 422 1082',
  '46.25 52.36 411 1535',
  '71.44 83.96 670 1911',
  '84.32 93.58 824 2255'],
 ['82.82 81.16 782 2153',
  '7.05 3.70 0.00 140',
  '9.05 4.10 0.00 148',
  '82.00 80.17 782 2115',
  '82.06 80.53 782 2164',
  '7.61 3.60 0.00 163',
  '9.85 4.40 0.00 188',
  '64.16 45.52 516 2048',
  '81.58 79.67 754 2120']]):
    rows.append((dict(method="BF16",model=model,format="BF16",weight_bits="16",activation_bits="16"),block[0]))
    for i,v in enumerate(block[1:]):
        rows.append((dict(method=["RTN","SmoothQuant","Quarot","MQuant"][i%4],model=model,
                     weight_bits="4",activation_bits="8",calibration=cal,
                     mixed_precision="Visual W8A8, LLM W4A8" if i<4 else "Visual W4A8, LLM W4A8"),v))
table(8,"Table 2",tasks,rows,notes="Bit fields describe the LLM. Visual setting is recorded separately.")
for (metric,unit,relative),block in zip([("Latency","s","Speedup"),("Memory","G","Improve")],[['0.257 0.286 +0.029 -10.14 0.220 -0.037 +16.82',
  '0.261 0.304 +0.043 -14.14 0.210 -0.051 +24.76',
  '0.559 0.652 +0.093 -14.29 0.432 -0.127 +20.24',
  '1.369 1.598 +0.229 -14.26 1.112 -0.257 +16.63',
  '2.820 3.175 +0.355 -11.14 2.357 -0.436 +19.63',
  '5.208 5.872 +0.664 -11.27 4.488 -0.720 +16.02',
  '8.380 9.393 +1.013 -10.78 7.469 -0.911 +12.19'],
 ['16.45 7.45 -9.00 +120.67 6.50 -9.95 +152.92',
  '16.45 7.45 -9.00 +120.67 6.50 -9.95 +152.92',
  '16.90 7.90 -9.00 +113.92 6.97 -9.93 +142.71',
  '17.82 8.82 -9.00 +100.00 7.85 -9.97 +119.93',
  '19.04 10.05 -8.99 +89.59 9.10 -9.94 +109.92',
  '20.58 11.58 -9.00 +77.60 10.61 -9.97 +96.45',
  '22.22 13.22 -9.00 +57.54 12.25 -9.97 +61.65']]):
    cfg=[dict(method="Pytorch",format="BF16",weight_bits="16",activation_bits="16"),
         dict(method="AWQ",weight_bits="4"),dict(method="MQuant",weight_bits="4",activation_bits="8")]
    cols=[dict(**cfg[0],metric=metric,unit=unit,direction="lower")]
    for m in cfg[1:]:
        cols.extend([dict(**m,metric=metric,unit=unit,direction="lower"),
                     dict(**m,metric=metric+" change vs Pytorch",unit=unit,direction="lower"),
                     dict(**m,metric=relative,unit="%",direction="higher")])
    table(9,"Table 3",cols,[(dict(protocol="Batch 1, square image "+n+" × "+n),v)
        for n,v in zip(["280","840","1400","1960","2520","3080","5600"],block)],
        benchmark="Multimodal inference",model="Qwen2-VL-7B",prompt="text-image-text, 15 textual tokens",
        notes="Printed changes and percentages preserved independently of absolute values. Device in Table 4 applies to its own linear-layer study.")
coverage("Tables 2 and 3 on pp. 8–9. Reported differences include inconsistencies. Table 1 and subsequent ablations, figures and appendix remain outside this extraction.")
