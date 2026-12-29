# QMoE. A shared BF16 cell across two precision columns is counted once.
base,large,c=["SwitchTransformer "+m for m in ("base128","large128","c2048")]
models=[base,large,c]
fp=dict(method="BF16",format="BF16",weight_bits="16")
two=dict(format="2-bit",weight_bits="2")
tern=dict(format="ternary")
gpu="NVIDIA A6000 48GB"
loss=dict(benchmark="C4",split="validation",metric="loss",direction="lower")
table(5,"Table 1",[dict(protocol="|E| = "+v) for v in ("1","4","16")],
      [(dict(method="QMoE"),"174.1 54.4 28.8")],model=base,benchmark="sparse encoder layer compression",
      calibration="10k samples",metric="time",unit="s",direction="lower")
table(5,"Table 2",[fp,dict(two,method="QMoE"),dict(tern,method="QMoE")],
      [(dict(protocol="No special token mask"),"1.73 1.86 2.16"),(dict(protocol="Special token mask"),"1.73 1.76 1.99")],
      model=base,calibration="10k samples",**loss)
table(5,"Table 3",[dict(method=m) for m in ("GPTQ","act","seq","act + seq")],[(dict(model=None),"1.99 2.23 1.99 2.28")],
      notes="Activation reordering and sequential execution. Table does not label the checkpoint.",**loss)
table(5,"Table 4",[two,tern],[(dict(model=m),v) for m,v in zip(models,["72.2 85.7","73.1 86.4","76.5 88.6"])],
      benchmark="compressed model",metric="natural sparsity",unit="%",method="QMoE")
table(9,"Table 5",[dict(model=m) for m in models],[(fp,"1.73 1.55 1.18")],**loss)
table(9,"Table 5",[dict(fmt,model=m) for m in models for fmt in [two,tern]],[
    (dict(method="RTN"),"2.27 4.54 1.96 2.79 1.33 2.15"),
    (dict(method="QMoE",calibration="0.5× default"),"1.78 2.11 1.54 1.70 1.22 1.27"),
    (dict(method="QMoE",calibration="1.0× default"),"1.76 1.99 1.56 1.69 1.20 1.26"),
    (dict(method="QMoE",calibration="2.0× default"),"1.76 1.93 1.57 1.64 1.21 1.26")],
    notes="Default 10K samples for 128 experts, 160K for 2048 experts. C4 first two training shards.",**loss)
table(9,"Table 6",[dict(benchmark=t) for t in ("arxiv","github","stackexch.","wiki")],
      [(fp,"1.31 0.99 1.15 1.20"),(dict(two,method="QMoE"),"1.34 1.05 1.17 1.24"),(dict(tern,method="QMoE"),"1.42 1.13 1.22 1.32")],
      model=c,metric="loss",direction="lower")
table(9,"Table 7",[dict(tern,metric="MoE compression ratio",unit="×",direction="higher"),dict(tern,metric="full compression ratio",unit="×",direction="higher"),
      dict(fp,metric="checkpoint size",unit="GB",direction="lower"),dict(tern,metric="checkpoint size",unit="GB",direction="lower")],
      [(dict(model=m),v) for m,v in zip(models,["17.06 11.76 14.9 1.27","18.34 13.32 52.7 3.96","20.07 19.81 3142 158.6"])],method="QMoE",benchmark="checkpoint compression")
for model,values in zip(models,["8.4 14.0 21.6","22.0 30.2 45.2","13.3 16.0 20.8"]):
    table(10,"Table 8",[dict(calibration=x+" samples") for x in ("80K 160K 320K" if model==c else "5K 10K 20K").split()],[(dict(model=model),values)],
          method="QMoE",hardware=gpu,metric="runtime",benchmark="compression",unit="h" if model==c else "min",direction="lower")
coverage("Tables 1–8. Includes compression time, validation losses and storage. Figure 5 distinguishes estimated and measured runtimes, and is not digitized.")
