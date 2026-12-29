defs=[dict(metric="model size",unit="MB",benchmark="model storage",direction="lower"),
    dict(metric="top-1 accuracy",unit="%",benchmark="ImageNet",direction="higher")]
models=["DeiT-T","DeiT-B","Swin-T","Swin-B"]
for m,orig,size,acc in zip(models,["20.8 71.70","177.6 81.12","84.4 80.49","240.4 83.44"],["5.2","44.4","21.1","60.1"],
    ["70.90 71.43 71.38 71.40 71.52","79.62 80.26 80.37 79.82 80.56","78.30 80.00 80.08 80.04 80.20","82.14 82.76 82.37 82.97"]):
    methods=["NaivePTQ","SmoothQuant"]+(["Repq-ViT"] if m!="Swin-B" else [])+["QADS","WADS"]
    table(7,"Table 2",defs,[(dict(method="Baseline (RB-LRA)",format="FP32",weight_bits="32"),orig)],model=m)
    table(7,"Table 2",defs[:1],[(dict(method="INT8 group",format="INT8",weight_bits="8"),size)],model=m,notes="One size printed for all INT8 rows in this block.")
    table(7,"Table 2",defs[1:],[(dict(method=t),v) for t,v in zip(methods,acc.split())],format="INT8",weight_bits="8",model=m)
for m,values in zip(models[1:],[["346.4 275.6 150.7","177.6 153.2 73.6","44.4 86.7 59.4"],
    ["113.2 98.5 61.1","84.4 83.6 38.6","21.1 67.3 27.4"],["352.4 287.4 140.5","240.4 226.3 102.2","60.1 155.3 96.2"]]):
    table(8,"Table 4",defs[:1]+[dict(hardware="Android, 3.36 GHz Cortex-X3"),
        dict(hardware="NVIDIA Jetson Xavier",protocol="TensorRT")],[
        (dict(method=t,format=fmt,weight_bits=w),v) for (t,fmt,w),v in zip([("Baseline","FP32","32"),("RB-LRA","FP32","32"),
        ("RB-LRA + WADS","INT8","8")],values)],model=m,benchmark="inference",metric="latency",unit="ms",direction="lower")
coverage("Tables 2 and 4, including latency on both devices. Low-rank controls, other comparisons and prose still to check.")
