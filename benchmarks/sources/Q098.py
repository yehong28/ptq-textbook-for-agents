# Quamba2: A Robust and Scalable Post-training Quantization Framework for Selective State Space Models
m = "Mamba2-8B"
fp = dict(method="FP16",weight_bits="16",activation_bits="16")
w8 = dict(method="Quamba2",weight_bits="8",activation_bits="8")
w4 = dict(method="Quamba2",weight_bits="4",activation_bits="8")
w16 = dict(method="Quamba2",weight_bits="4",activation_bits="16")
lat = dict(metric="SSD latency",unit="ms",direction="lower")
table(6, "Table 3", [dict(protocol="Batch 8, sequence length "+s) for s in ["256","512","1024","2048"]], [
    (dict(method="FP16",activation_bits="16",**lat),"0.82 1.61 3.51 7.22"),
    (dict(method="Int8 (Ours)",activation_bits="8",**lat),"0.76 1.47 2.97 6.07"),
    (dict(method="Int8 (Ours)",activation_bits="8",metric="speedup",unit="×",direction="higher"),"1.08 1.10 1.18 1.19"),
], benchmark="SSD profiling",model=m)
table(6, "Table 4", [fp,w8,w4,w16], [
    (dict(model="Mamba1-2.8B"),"5.3 2.8 1.5 1.5"),
    (dict(model="Mamba2-2.7B"),"5.2 2.7 1.4 1.4"),
    (dict(model=m),"15.7 7.9 4.0 4.0"),
], benchmark="Mamba model storage",metric="model size",unit="GB",direction="lower")
quamba = {**w8,"method":"Quamba"}
table(7, "Table 5", [dict(hardware=h,metric=t,protocol=p) for h in ["Nvidia A5000","Orin Nano 8G"]
        for t,p in [("TPOT","Batch 1"),("TTFT","Batch 1, 1024 tokens")]], [
    (fp,"22.73 197.80 OOM OOM"),
    (quamba,"14.12 124.01 OOM OOM"),
    (w8,"12.61 122.33 OOM OOM"),
    (w4,"7.43 140.78 79.91 2088.03"),
    (w16,"7.58 209.19 78.77 2316.23"),
], model=m, benchmark="Generation", unit="ms", direction="lower")
table(7, "Table 6", [dict(model=t) for t in ["Mamba1-1.4B","Mamba1-2.8B","Mamba2-2.7B",m]], [
    (fp,"58.6 62.2 62.4 70.8"),
    (quamba,"57.3 61.5 57.3 67.0"),
    ({**w8,"method":"MambaQuant"},"58.3 62.1 - -"),
    (w8,"57.5 61.8 62.1 69.9"),
    ({**w4,"method":"MambaQuant"},"54.3 58.5 - -"),
    (w4,"56.7 61.0 61.4 69.4"),
    (w16,"57.5 61.9 62.3 70.2"),
], benchmark="ARC-E, ARC-C, PIQA, WinoGrande, HellaSwag", shots="0",
   metric="average accuracy",direction="higher",unit="%")
acc = dict(metric="accuracy",direction="higher",unit="%")
lamb = dict(benchmark="LAMBADA",**acc)
tasks = [dict(shots="0",**lamb), dict(benchmark="MMLU",shots="5",**acc)]
time = dict(benchmark="Generation",metric="TTFT",unit="ms",direction="lower")
mixed = dict(weight_bits="4",mixed_precision="A8:A16 = 42:14")
table(7, "Table 7", tasks+[time], [
    (fp,"70.9 47.0 197.80"),
    (dict(mixed_precision="A8:A16 = 56:0",**w4),"68.8 41.2 140.78"),
    (dict(mixed_precision="A8:A16 = 0:56",**w16),"70.6 45.3 209.19"),
], model=m)
table(7, "Table 7", tasks, [
    (dict(method="Quamba2 HC-last",**mixed),"68.3 42.1"),
    (dict(method="Quamba2 HC-first",**mixed),"68.9 43.1"),
    (dict(method="Quamba2 Auto",**mixed),"69.1 44.0"),
], model=m)
table(7, "Table 7", [time], [
    (dict(method="Quamba2 mixed",notes="Single TTFT cell spanning three mixed configurations",**mixed),"158.36")
], model=m)
table(8, "Table 8", [lamb], [
    (fp,"71.2"),
    (dict(protocol="PerG + Had",**w4),"53.8"),
    (dict(protocol="PerG + GPTQ + Had",**w4),"55.1"),
    (dict(protocol="PerG + GPTQ + Had + PerSG",**w4),"60.7"),
    (dict(protocol="PerG + GPTQ + Had + PerSG + SnC",**w4),"68.8"),
], model=m)
table(8, "Table 9", [lamb], [
    (fp,"71.2"),
    (dict(protocol="PerG",**w16),"64.7"),
    (dict(protocol="PerG + Had",**w16),"69.6"),
    (dict(protocol="PerG + GPTQ",**w16),"69.2"),
    (dict(protocol="PerG + GPTQ + Had",**w16),"71.2"),
], model=m)
table(8, "Table 10", [fp]+[dict(protocol=p,**w4) for p in ["Blocks","+ 4-bit lm head","+ 4-bit embedding","+ both"]], [
    (dict(model="Quamba2-130M"),"43.7 37.6 37.0 33.4 33.4"),
    (dict(model="Quamba2-370M"),"53.1 50.5 50.3 46.2 46.6"),
    (dict(model="Quamba2-2.7B"),"69.5 65.8 66.1 66.0 65.7"),
    (dict(model="Quamba2-8B"),"70.9 68.5 68.3 69.0 68.8"),
], **lamb)
coverage("Numeric Tables 3–10. Tables 1–2 summarize supported configurations. Table 7 has one TTFT for mixed precision. Table 8 lists fail for PerG alone. This cell is excluded from numeric results. Different LAMBADA baselines retained as printed. Figures and appendices excluded.")
