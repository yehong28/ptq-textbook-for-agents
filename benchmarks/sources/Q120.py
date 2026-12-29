# STAR: Learning Diverse Robot Skill Abstractions through Rotation-Augmented Vector Quantization
table(6,"Table 1",[dict(benchmark=b) for b in "LIBERO-Object LIBERO-Spatial LIBERO-Goal LIBERO-Long LIBERO-90 Overall".split()],[
    (dict(model="Octo†",method="Octo†"),["85.7 ±0.9","78.9 ±1.0","84.6 ±0.9","51.1 ±1.3","-","75.1 ±0.6"]),
    (dict(model="OpenVLA†",method="OpenVLA†"),["88.4 ±0.8","84.7 ±0.9","79.2 ±1.0","53.7 ±1.3","-","76.5 ±0.6"]),
    (dict(model="ResNet-T",method="ResNet-T"),["78.9 ±1.4","75.7 ±1.9","52.7 ±2.4","45.0 ±1.1","83.9 ±1.5","67.3 ±0.9"]),
    (dict(model="Diffusion Policy",method="Diffusion Policy"),["62.6 ±2.8","69.5 ±1.8","54.6 ±0.5","51.2 ±3.0","75.3 ±0.7","62.6 ±0.6"]),
    (dict(model="ACT",method="ACT"),["78.8 ±1.2","82.0 ±0.5","66.1 ±1.6","44.0 ±0.5","63.4 ±5.8","66.8 ±1.1"]),
    (dict(model="VQ-BeT",method="VQ-BeT"),["90.3 ±1.5","88.7 ±2.0","61.3 ±1.0","59.7 ±0.2","84.2 ±0.3","76.8 ±0.5"]),
    (dict(model="QueST",method="QueST"),["90.0 ±1.1","84.5 ±0.2","76.7 ±0.9","69.1 ±1.0","87.4 ±0.4","81.5 ±0.6"]),
    (dict(model="STAR",method="Ours"),["98.3 ±0.2","95.5 ±0.6","95.0 ±0.7","88.5 ±0.3","90.8 ±0.2","93.6 ±0.1"]),
],metric="Normalized score",direction="higher",notes="Vector-quantized skills. Mean and standard deviation over three seeds. † results cited from original papers.")
coverage("Table 1 LIBERO tasks and reported overall scores. Omits ablations and sequential manipulation breakdown.")
