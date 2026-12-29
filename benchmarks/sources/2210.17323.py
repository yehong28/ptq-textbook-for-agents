# GPTQ arXiv v2, §5. The printed 571. and 571 are distinct transcriptions.
models = ["ResNet18", "ResNet50"]
vision = dict(metric="reported vision score", unit="%", benchmark=None,
              notes="The main text refers to the Frantar et al. setup without naming the dataset in Table 1.")
table(7,"Table 1", [dict(model=m) for m in models],[(dict(method="reference"),"69.76 76.13")], **vision)
table(7,"Table 1",[dict(model=m,weight_bits=b) for m in models for b in ("4","3")],[
    (dict(method="AdaRound"),"69.34 68.37 75.84 75.14"),
    (dict(method="AdaQuant"),"68.12 59.21 74.68 64.98"),
    (dict(method="BRECQ"),"69.37 68.47 75.88 75.32"),
    (dict(method="OBQ"),"69.56 68.69 75.72 75.24"),
    (dict(method="GPTQ"),"69.37 67.88 75.71 74.87")], **vision)
cal="128 random C4 segments of 2048 tokens"
sizes={"OPT":"125M 350M 1.3B 2.7B 6.7B 13B 30B 66B 175B","BLOOM":"560M 1.1B 1.7B 3B 7.1B 176B"}
for family,units,times in [("OPT","m m h h","20.9 44.9 1.6 4.2"),("BLOOM","m m m h","2.9 5.2 10.0 3.8")]:
    table(7,"Table 2",[dict(model=family+"-"+size,unit=unit) for size,unit in zip(sizes[family].split()[-4:],units.split())],
          [(dict(method="GPTQ"),times)],calibration=cal,benchmark="full quantization",metric="runtime",direction="lower",hardware="1 NVIDIA A100 80GB")
def config(b,method="GPTQ",g=None):
    r=dict(method=method,weight_bits=b)
    if b=="16":
        return dict(**r,format="FP16")
    r["format"]="uniform asymmetric min-max per group" if g else "uniform asymmetric per row"
    if g:
        r["group_size"]=g
    if method=="GPTQ":
        r["calibration"]=cal
    return r
wiki=dict(benchmark="WikiText2",metric="perplexity",direction="lower")
normal=[config("16","full"),config("4","RTN"),config("4"),config("3","RTN"),config("3")]
for family,number,rows in [("OPT",3,[
    "27.65 22.00 14.63 12.47 10.86 10.13 9.56 9.34 8.34",
    "37.28 25.94 48.17 16.92 12.10 11.32 10.98 110 10.54",
    "31.12 24.24 15.47 12.87 11.39 10.31 9.63 9.55 8.37",
    "1.3e3 64.57 1.3e4 1.6e4 5.8e3 3.4e3 1.6e3 6.1e3 7.3e3",
    "53.85 33.79 20.97 16.88 14.86 11.61 10.27 14.16 8.68"]),
    ("BLOOM",4,["22.42 17.69 15.39 13.48 11.37 8.11",
    "25.90 22.00 16.97 14.76 12.10 8.37","24.03 19.05 16.48 14.20 11.73 8.21",
    "57.08 50.19 63.59 39.36 17.38 571","32.31 25.08 21.11 17.40 13.47 8.64"])]:
    table(7,"Table "+str(number),[dict(model=family+"-"+s) for s in sizes[family].split()],list(zip(normal,rows)),**wiki)
tasks=[wiki,dict(wiki,benchmark="PTB"),dict(wiki,benchmark="C4"),
       dict(benchmark="LAMBADA",metric="accuracy",direction="higher",shots="0",notes="Table prints the accuracy without a percent sign.")]
table(8,"Table 5",[dict(t,model=m) for m in ("OPT-175B","BLOOM-176B") for t in tasks],[
    (config("16","Baseline"),"8.34 12.01 10.13 75.59 8.11 14.59 11.71 67.40"),
    (normal[1],"10.54 14.22 11.61 71.34 8.37 15.00 12.04 66.70"),
    (normal[2],"8.37 12.26 10.28 76.80 8.21 14.75 11.81 67.71"),
    (normal[3],"7.3e3 8.0e3 4.6e3 0 571. 107. 598. 0.17"),
    (normal[4],"8.68 12.68 10.67 76.19 8.64 15.57 12.27 65.10"),
    (config("3",g="1024"),"8.45 12.48 10.47 77.39 8.35 15.01 11.98 67.47"),
    (config("3",g="128"),"8.45 12.37 10.36 76.42 8.26 14.89 11.85 67.86")])
for gpu,baseline,quant,score in [("A6000 48GB","8","2","589 130 4.53"),("A100 80GB","5","1","230 71 3.24")]:
    latency=dict(metric="average latency per token",unit="ms",direction="lower")
    a=dict(config("16","FP16"),hardware=baseline+" × "+gpu)
    b=dict(normal[4],hardware=quant+" × "+gpu,mixed_precision="FP16 embeddings and output layer")
    table(8,"Table 6",[dict(a,**latency),dict(b,**latency),dict(b,metric="speedup over FP16",direction="higher",unit="×",notes="Reference uses "+a["hardware"]),a,b],
          [({},score+" "+baseline+" "+quant)],model="OPT-175B",benchmark="generation",metric="GPU count",unit="GPUs",direction="lower",protocol="batch 1, length 128")
table(8,"Practical Speedups",[dict(normal[4],metric="model memory",mixed_precision="FP16 embeddings and output layer"),
    dict(normal[4],metric="KV history memory",protocol="2048 tokens")],[({},"≈63 ≈9")],benchmark="generation",model="OPT-175B",direction="lower",unit="GB")
table(8,"Practical Speedups",[config("16","FP16"),config("8","LLM.int8()")|{"format":None},normal[4]],
      [({},"5 3 1")],metric="GPU count",unit="GPUs",direction="lower",model="OPT-175B",benchmark="inference",hardware="A100 80GB")
table(9,"Table 7",[normal[0],dict(config("2",g="128"),effective_bits="≈2.2"),config("2",g="64"),
     dict(config("2",g="32"),effective_bits="≈2.6"),normal[4]],[
    (dict(model="OPT-175B"),"8.34 9.58 9.18 8.94 8.68"),(dict(model="BLOOM-176B",notes="BLOOM in the table, largest variant per adjacent text."),"8.11 9.55 9.17 8.83 8.64")],**wiki)
table(9,"Extreme Quantization",[dict(method="GPTQ",format="ternary (-1,0,+1)",group_size="8",calibration=cal)],[(dict(model="OPT-175B"),"9.20")],**wiki)
coverage("Tables 1–7, plus memory and GPU counts on p. 8 and ternary perplexity on p. 9. Repeated scores kept. Other narrative comparisons and plots not exhaustively transcribed. No appendix results.")
