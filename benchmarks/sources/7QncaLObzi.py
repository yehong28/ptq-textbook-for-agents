# First manuscript record. The other catalog entry has different backbones and cutoffs.
table(6,"Table 1",[
    dict(model="ResNet",benchmark="CIFAR100",metric="mAP@10"),
    dict(model="CLIP ViT 32 × 32",benchmark="ImageNet1K",metric="mAP@10"),
    dict(model="ResNeXtC3D",benchmark="Moments-in-Time",metric="mAP@50"),
    dict(model=None,benchmark="Retrieval",metric="Relative speed",unit="×")
],[(dict(method=m,format=f),v) for m,f,v in [
    ("Euclidean","Full precision","0.674 0.576 0.140 1.00"),
    ("Hyperspherical","Full precision","0.704 0.590 0.142 0.83"),
    ("Hyperbolic","Full precision","0.708 0.613 0.161 0.21"),
    ("Euclidean","Binary embedding","0.665 0.556 0.119 4.71"),
    ("Hyperspherical","Binary embedding","0.695 0.589 0.142 4.71"),
    ("Hyperbolic","Binary embedding","0.706 0.608 0.158 4.71")
]],direction="higher",hardware="Single Nvidia A6000",protocol="Frozen backbones",
   notes="Binary hyperbolic embeddings use 512 bits. Only one speed column is given.")
coverage("Table 1 on p. 6, retrieval and speed. Later ablations remain untranscribed. The manuscript with key KmdwGYbMv0 uses different cutoffs.")
