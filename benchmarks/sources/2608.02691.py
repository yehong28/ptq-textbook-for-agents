# Output-Aware Rotation for INT2 KV-Cache Quantization
models = ["Qwen3-4B-Thinking-2507","Qwen3-8B","Phi4-14B-reasoning-plus"]
table(5,"Table 1",[dict(benchmark=b) for b in ["AIME24","AIME25","GPQA","MBPP+","LiveCodeBench v6","Mean"]],[
    (dict(method="BF16",model=models[0],effective_bits="16"), ["78.00 ± 6.91","71.33 ± 3.80","64.55 ± 2.30","77.31 ± 0.87","46.71 ± 2.05","67.58"]),
    (dict(method="TurboQuant (no MP)",model=models[0],effective_bits="3.25",notes="One run"), ["10.00","16.67","41.92","23.02","1.71","18.66"]),
    (dict(method="QuaRot-INT2",model=models[0],effective_bits="2.32"), ["0.00 ± 0.00","0.00 ± 0.00","6.06 ± 1.18","5.61 ± 2.36","1.37 ± 0.31","2.61"]),
    (dict(method="QuaRot-INT2 + OptR",model=models[0],effective_bits="2.32"), ["69.33 ± 4.35","60.67 ± 4.35","62.12 ± 2.92","78.31 ± 1.23","37.71 ± 0.81","61.63"]),
    (dict(method="OSCAR",model=models[0],effective_bits="2.32"), ["68.67 ± 2.98","63.33 ± 4.08","62.02 ± 1.73","75.66 ± 0.84","43.89 ± 0.75","62.71"]),
    (dict(method="OSCAR + OptR",model=models[0],effective_bits="2.32"), ["72.00 ± 1.83","70.67 ± 2.79","62.83 ± 2.22","76.83 ± 0.91","44.57 ± 0.90","65.38"]),
    (dict(method="BF16",model=models[1],effective_bits="16"), ["76.00 ± 6.41","68.00 ± 2.98","55.76 ± 2.16","79.15 ± 1.48","49.37 ± 0.65","65.66"]),
    (dict(method="TurboQuant (no MP)",model=models[1],effective_bits="3.25",notes="One run"), ["53.33","40.00","45.96","58.99","21.14","43.88"]),
    (dict(method="QuaRot-INT2",model=models[1],effective_bits="2.32"), ["16.00 ± 5.48","17.33 ± 4.35","42.12 ± 1.54","49.10 ± 1.00","5.26 ± 1.24","25.96"]),
    (dict(method="QuaRot-INT2 + OptR",model=models[1],effective_bits="2.32"), ["76.00 ± 4.35","66.67 ± 3.33","57.58 ± 2.45","80.63 ± 1.14","39.77 ± 1.54","64.13"]),
    (dict(method="OSCAR",model=models[1],effective_bits="2.32"), ["72.00 ± 3.80","54.67 ± 3.80","56.26 ± 3.25","78.73 ± 0.44","45.03 ± 2.26","61.34"]),
    (dict(method="OSCAR + OptR",model=models[1],effective_bits="2.32"), ["76.67 ± 2.36","66.00 ± 4.94","58.99 ± 2.56","79.21 ± 0.55","47.54 ± 0.48","65.68"]),
    (dict(method="BF16",model=models[2],effective_bits="16"), ["70.00 ± 4.71","60.67 ± 4.94","45.56 ± 2.09","77.18 ± 2.16","39.43 ± 2.06","58.57"]),
    (dict(method="TurboQuant (no MP)",model=models[2],effective_bits="3.25",notes="One run"), ["60.00","53.33","46.97","74.60","33.14","53.61"]),
    (dict(method="QuaRot-INT2",model=models[2],effective_bits="2.32"), ["61.33 ± 4.47","46.00 ± 5.48","46.77 ± 3.40","75.82 ± 1.16","34.97 ± 1.48","52.98"]),
    (dict(method="QuaRot-INT2 + OptR",model=models[2],effective_bits="2.32"), ["64.00 ± 3.65","52.00 ± 2.98","47.58 ± 2.91","76.70 ± 0.67","36.00 ± 0.57","55.26"]),
    (dict(method="OSCAR",model=models[2],effective_bits="2.32"), ["62.67 ± 2.79","49.33 ± 3.65","43.84 ± 2.71","73.02 ± 1.44","34.29 ± 1.04","52.63"]),
    (dict(method="OSCAR + OptR",model=models[2],effective_bits="2.32"), ["65.33 ± 5.06","58.00 ± 5.58","46.16 ± 1.50","73.44 ± 0.55","35.09 ± 1.11","55.60"]),
],metric="accuracy",direction="higher",protocol="KV-cache comparison",notes="Mean ± SD across five seeds. Effective bits per KV-cache element.")
table(6,"Table 2",[dict(split=x) for x in ["4k","8k","16k","32k","64k"]],[
    (dict(method="BF16",model=models[0]), ["99.90 ± 0.08","99.60 ± 0.07","98.19 ± 0.08","97.13 ± 0.11","88.76 ± 0.47"]),
    (dict(method="QuaRot-INT2",model=models[0]), ["3.08 ± 0.19","8.26 ± 0.85","0.00 ± 0.00","6.14 ± 1.11","0.72 ± 0.16"]),
    (dict(method="QuaRot-INT2 + OptR",model=models[0]), ["99.78 ± 0.17","99.02 ± 0.38","95.59 ± 0.52","74.69 ± 0.99","46.86 ± 1.77"]),
    (dict(method="OSCAR",model=models[0]), ["99.29 ± 0.31","97.59 ± 0.50","93.78 ± 0.33","77.75 ± 0.64","55.72 ± 1.44"]),
    (dict(method="OSCAR + OptR",model=models[0]), ["99.42 ± 0.27","98.57 ± 0.17","95.31 ± 0.10","84.98 ± 0.45","69.58 ± 1.31"]),
    (dict(method="BF16",model=models[1]), ["99.83 ± 0.11","99.93 ± 0.02","99.45 ± 0.08","98.70 ± 0.49","84.22 ± 1.41"]),
    (dict(method="QuaRot-INT2",model=models[1]), ["84.97 ± 0.09","41.73 ± 5.75","18.16 ± 1.14","13.03 ± 1.71","0.04 ± 0.07"]),
    (dict(method="QuaRot-INT2 + OptR",model=models[1]), ["99.40 ± 0.29","98.76 ± 0.57","96.14 ± 0.35","86.37 ± 0.72","70.02 ± 1.79"]),
    (dict(method="OSCAR",model=models[1]), ["99.59 ± 0.15","97.94 ± 0.28","94.39 ± 0.29","83.76 ± 0.58","57.54 ± 1.82"]),
    (dict(method="OSCAR + OptR",model=models[1]), ["99.60 ± 0.11","98.16 ± 0.63","95.50 ± 0.65","86.42 ± 0.55","68.65 ± 0.80"]),
    (dict(method="BF16",model=models[2]), ["98.50 ± 0.45","97.54 ± 0.59","97.76 ± 0.70","92.13 ± 1.34","N/A"]),
    (dict(method="QuaRot-INT2",model=models[2]), ["96.28 ± 0.44","92.28 ± 1.31","84.54 ± 0.52","69.65 ± 0.94","N/A"]),
    (dict(method="QuaRot-INT2 + OptR",model=models[2]), ["97.62 ± 0.21","94.02 ± 0.80","89.98 ± 0.52","76.21 ± 0.53","N/A"]),
    (dict(method="OSCAR",model=models[2]), ["95.62 ± 1.02","90.50 ± 0.24","84.59 ± 0.86","70.09 ± 0.59","N/A"]),
    (dict(method="OSCAR + OptR",model=models[2]), ["96.30 ± 0.37","93.42 ± 0.35","87.64 ± 0.45","75.36 ± 0.85","N/A"]),
],benchmark="RULER-NIAH",metric="retrieval accuracy",direction="higher",protocol="Mean ± SD over three seeds, 800 examples per seed",
    notes="Context length in tokens. Phi4 supports up to 32k.")
table(6,"Table 3",[dict(benchmark="AIME25")],[
    (dict(protocol="Cache reconstruction"),["65.33 ± 6.91"]),
    (dict(protocol="Pre-WO attention readout"),["62.67 ± 2.79"]),
    (dict(protocol="Post-WO attention output"),["70.67 ± 2.79"]),
],method="OSCAR + OptR",model=models[0],metric="accuracy",direction="higher",notes="Five seeds, mean ± SD.")
table(7,"Table 4",[dict(model=models[i]) for i in (0,2)],[
    (dict(method="BF16"), ["71.33 ± 3.80","60.67 ± 4.94"]),
    (dict(method="OSCAR"), ["63.33 ± 4.08","49.33 ± 3.65"]),
    (dict(method="OSCAR + Key Reparam"), ["66.00 ± 4.71","54.67 ± 6.91"]),
    (dict(method="OSCAR + OptR"), ["70.67 ± 2.79","58.00 ± 5.58"]),
], benchmark="AIME25",metric="accuracy",direction="higher",notes="Five seeds, mean ± SD.")
coverage("All four main tables with uncertainty and effective precision as reported. The untested Phi4 64k entries remain N/A. Excludes timing plots and supplementary results.")
