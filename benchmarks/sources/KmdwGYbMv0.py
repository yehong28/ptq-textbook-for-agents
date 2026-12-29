# Distinct version of Binary Hyperbolic Embeddings, with Swin backbones.
settings=[("Euclidean","16384","Full precision"),("Hyperspherical","8192","Full precision"),("Hyperbolic","8192","Full precision"),
          ("Euclidean","1024","Binary"),("Hyperspherical","512","Binary"),("Hyperbolic","512","Binary")]
table(6,"Table 1",[dict(benchmark=b,model=m,metric=metric,unit=u) for b,m in
    [("CIFAR100","Swin 32 × 32"),("ImageNet1K","Swin 32 × 32"),("Moments-in-Time","3D Swin")]
    for metric,u in [("mAP@50",None),("SmAP@50",None),("Relative speed","x")]],
    [(dict(method=m,protocol="Frozen backbone, "+bits+" bits per embedding",format=fmt),v) for (m,bits,fmt),v in zip(settings,[
        "0.7938±0.0014 0.8868±0.0029 1.00 0.6324±0.0037 0.6879±0.0035 1.00 0.1598±0.0002 0.2371±0.0025 1.00",
        "0.8110±0.0037 0.8953±0.0021 0.99 0.6314±0.0019 0.6870±0.0021 1.01 0.1624±0.0015 0.2408±0.0022 1.00",
        "0.8078±0.0015 0.9017±0.0014 0.22 0.6344±0.0011 0.6894±0.0010 0.18 0.1780±0.0001 0.2578±0.0019 0.21",
        "0.6127±0.0005 0.7827±0.0002 2.21 0.6299±0.0008 0.6840±0.0076 2.28 0.1387±0.0013 0.2080±0.0017 2.29",
        "0.7943±0.0006 0.8847±0.0004 4.19 0.6320±0.0015 0.6863±0.0017 8.25 0.1584±0.0018 0.2303±0.0019 4.47",
        "0.7948±0.0023 0.9014±0.0007 4.20 0.6358±0.0018 0.6992±0.0017 8.24 0.1769±0.0015 0.2536±0.0018 4.50"
    ])],direction="higher",hardware="Single Nvidia A6000")
table(6,"Table 2",[
    dict(metric="mAP@50",direction="higher"),dict(metric="SmAP@50",direction="higher"),
    dict(metric="Index size",unit="MB",direction="lower"),dict(metric="Retrieval time",unit="s",direction="lower")
],[(dict(method=m),v) for m,v in [
    ("Euclidean-512D","0.6324±0.0037 0.6879±0.0035 102 2.83±0.07"),
    ("Euclidean-256D","0.5847±0.0004 0.6374±0.0003 51 1.11±0.04"),
    ("Hyperbolic-256D","0.6344±0.0011 0.6894±0.0010 51 1.11±0.06"),
    ("BinaryHyperbolic-256bit","0.6320±0.0014 0.6875±0.0015 1.5 0.28±0.03"),
    ("BinaryEuclidean-512bit","0.5849±0.0024 0.6376±0.0015 3 1.03±0.04"),
    ("BinaryHyperbolic-512bit","0.6358±0.0006 0.6992±0.0005 3 1.04±0.03")
]],model="Swin 32 × 32",benchmark="ImageNet1K",split="val",evaluator="FAISS",hardware="Single Nvidia A6000")
coverage("Table 1 and Table 2 on p. 6. Subsequent ablations omitted. Retrieval cutoff and backbones differ from 7QncaLObzi.")
