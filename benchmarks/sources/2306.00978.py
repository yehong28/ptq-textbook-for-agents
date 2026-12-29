# AWQ v6. Figure cells read from printed labels, not estimated from axes.
fp=dict(method="FP16",format="FP16",weight_bits="16")
def q(method="AWQ",bits="4",group="128",**more):
    d=dict(method=method,weight_bits=bits,group_size=group,format="INT"+bits)
    if "AWQ" in method:
        d["calibration"]="Pile, §5.1"
    return dict(d,**more)
def models(names):
    return [dict(model=m) for m in names.split()]
wiki=dict(benchmark="WikiText-2",direction="lower",metric="perplexity")
opt=models("OPT-1.3B OPT-2.7B OPT-6.7B OPT-13B OPT-30B")
t1=[fp,q("RTN","3")]+[q("RTN + "+basis,"3",mixed_precision=pct+" FP16") for basis in ("activation selection","weight selection","random selection") for pct in ("0.1%","1%","3%")]
table(4,"Table 1",t1,[(opt[0],"14.62 119.00 25.03 16.91 16.68 108.71 98.55 98.08 119.76 109.38 61.49"),
    (opt[2],"10.86 23.54 11.58 11.39 11.36 23.41 22.37 22.45 23.54 24.23 24.22"),
    (opt[3],"10.13 46.04 10.51 10.43 10.42 46.07 48.96 54.49 44.87 42.00 39.71")],**dict(wiki,benchmark="WikiText"))
table(4,"Table 2",[dict(method="scale 1% salient channels",protocol="s = "+v) for v in "1 1.25 1.5 2 4".split()],
    [(opt[2],"23.54 12.87 12.48 11.92 12.36")],**wiki)
table(4,"Table 3",opt,[(fp,"14.62 12.47 10.86 10.13 9.56"),(q("RTN","3"),"119.47 298.00 23.54 46.04 18.80"),
    (q("1% FP16","3",mixed_precision="1% FP16"),"16.91 13.69 11.39 10.43 9.85"),
    (q("s = 2","3"),"18.63 14.94 11.92 10.80 10.32"),(q(bits="3"),"16.32 13.58 11.39 10.56 9.77")],**wiki)
llama=models("Llama-2-7B Llama-2-13B Llama-2-70B LLaMA-7B LLaMA-13B LLaMA-30B LLaMA-65B")
table(7,"Table 4",llama,[(fp,"5.47 4.88 3.32 5.68 5.09 4.10 3.53"),
    (q("RTN","3"),"6.66 5.52 3.98 7.01 5.88 4.88 4.24"),(q("GPTQ","3"),"6.43 5.48 3.88 8.81 5.66 4.88 4.17"),
    (q("GPTQ-R","3"),"6.42 5.41 3.86 6.53 5.64 4.74 4.21"),(q(bits="3"),"6.24 5.32 3.74 6.35 5.52 4.61 3.95"),
    (q("RTN"),"5.73 4.98 3.46 5.96 5.25 4.23 3.67"),(q("GPTQ"),"5.69 4.98 3.42 6.22 5.23 4.24 3.66"),
    (q("GPTQ-R"),"5.63 4.99 3.43 5.83 5.20 4.22 3.66"),(q(),"5.60 4.97 3.41 5.78 5.19 4.21 3.62")],**wiki)
table(7,"Table 5",[dict(model="Mixtral-8x7B",checkpoint="Mixtral-8x7B-Instruct-v0.1"),dict(model="Mistral-7B",checkpoint="Mistral-7B-Instruct-v0.2")],
    [(fp,"5.94 4.14"),(q(),"6.05 4.30"),(q(bits="3"),"6.52 4.83")],**wiki)
table(7,"Figure 5",[dict(model=m,metric=stat,direction=d) for m in ("Vicuna-7B","Vicuna-13B") for stat,d in (("wins","higher"),("ties",None),("losses","lower"))],
    [(q("RTN","3"),"6 3 71 14 9 57"),(q("GPTQ","3"),"4 1 75 17 6 57"),(q(bits="3"),"23 5 52 22 11 47")],
    benchmark="Vicuna evaluation",unit="cases",evaluator="GPT-4",protocol="Quantized vs FP16, Chiang et al. 2023")
table(8,"Table 6",[dict(shots=s) for s in "0 4 8 16 32".split()]+[dict(shots="32",metric="CIDEr difference from FP16")],[
    (fp,"63.73 72.18 76.95 79.74 81.70 -"),(q("RTN"),"60.24 68.07 72.46 74.09 77.13 -4.57"),
    (q("GPTQ"),"59.72 67.68 72.53 74.98 74.98 -6.72"),(q(),"62.57 71.02 74.75 78.23 80.53 -1.17"),
    (q("RTN","3"),"46.07 55.13 60.46 63.21 64.79 -16.91"),(q("GPTQ","3"),"29.84 50.77 56.55 60.54 64.77 -16.93"),
    (q(bits="3"),"56.33 64.73 68.79 72.86 74.47 -7.23")],benchmark="COCO Captioning",model="OpenFlamingo-9B",metric="CIDEr",direction="higher")
table(8,"Table 7",[dict(benchmark=b) for b in "VQAv2 GQA VizWiz SQA-I VQA-T POPE MME MMB SEED llava-bench MM-Vet".split()],[
    (dict(model="VILA-7B",method="VILA-7B"),"80.3 63.1 59.6 68.0 62.6 86.3 1489.4 69.8 61.7 75.2 35.1"),
    (q(model="VILA-7B"),"80.1 63.0 57.8 68.0 61.9 85.3 1486.3 68.8 61.3 75.8 35.9"),
    (dict(model="VILA-13B",method="VILA-13B"),"80.5 63.6 63.1 70.5 64.0 86.3 1553.6 73.8 62.8 78.3 42.6"),
    (q(model="VILA-13B"),"80.4 63.6 63.0 71.2 63.5 87.0 1552.9 73.6 62.2 77.6 42.0")],
    metric="Accuracy (table heading)",direction="higher",notes="Native task scales differ, including MME. Do not combine across columns.")
table(8,"Table 8",[dict(benchmark="MBPP",metric=m,model="CodeLlama-7b-Instruct-hf") for m in ["pass@1","pass@10"]]+
    [dict(o,benchmark="GSM8K",metric="reported score") for o in llama[:3]],[
    (fp,"38.53 49.77 13.87 26.16 56.41"),(q("RTN"),"37.51 48.49 11.07 21.23 53.98"),(q("GPTQ"),"31.97 44.75 12.13 24.26 56.03"),
    (q(),"40.64 49.25 13.57 25.25 56.40")],direction="higher")
table(9,"Table 9",opt,[(fp,"14.62 12.47 10.86 10.13 9.56"),(q("RTN","2","64"),"10476 193210 7622 17564 8170"),
    (q("GPTQ","2","64"),"46.67 28.15 16.65 16.74 11.75"),(q("AWQ + GPTQ","2","64"),"35.71 25.70 15.71 13.25 11.38")],**wiki)
table(10,"Figure 8(b)",[q(method,"3",benchmark=dataset) for method in ("GPTQ","AWQ") for dataset in ("PubMed","Enron")],
    [(dict(calibration="PubMed"),"32.48 50.41 32.56 45.07"),(dict(calibration="Enron"),"34.81 45.52 33.16 44.57")],
    model="OPT-6.7B",metric="perplexity",direction="lower",protocol="1k evaluation samples, disjoint calibration and evaluation sets")
tiny=q("TinyChat AWQ",activation_bits="16")
throughput=dict(benchmark="generation",metric="throughput",direction="higher",unit="tokens/s",protocol="batch 1, prompt 4 tokens, 200 generated tokens, median latency per §5.4")
for gpu,scores in [("RTX 4090",["52 62 194","OOM OOM 110","59 63 158","OOM OOM 49","33 53 124"]),
                   ("Jetson Orin",["11 12 39","OOM OOM 21","11 12 38","OOM OOM 9","7 9 22"]),
                   ("RTX 4070 laptop 8GB",["OOM OOM 61","OOM OOM 33","OOM OOM 60",None,"OOM OOM 52"])]:
    names=models("Llama-2-7B Llama-2-13B MPT-7B MPT-30B Falcon-7B")
    # A single FP16 OOM annotation spans the two baselines. Preserve it once.
    for name,vals in zip(names,scores):
        if vals is None:continue
        if "OOM" in vals:
            cols=[dict(fp,notes="One shared FP16 OOM label"),tiny]
            vals=vals.split()[1:]
        else:cols=[dict(fp,method="Huggingface FP16"),dict(fp,method="TinyChat FP16"),tiny]
        table(10,"Figure 9",cols,[(name,vals)],hardware=gpu,**throughput)
table(10,"Table 10",[dict(hardware=h) for h in ("A100","4090","Orin")],[
    (dict(fp,model="VILA-7B"),"81.6 58.5 11.5"),(dict(tiny,model="VILA-7B"),"155.3 168.1 35.6"),
    (dict(fp,model="VILA-13B"),"48.5 OOM 6.1"),(dict(tiny,model="VILA-13B"),"102.1 99.0 17.5")],
    benchmark="VILA deployment",metric="throughput",direction="higher",notes="Table 10 does not print a unit.")
for names,methods,values in [
    ("Llama-2-7B Llama-2-13B LLaMA-30B Llama-2-70B",["AutoGPTQ","llama.cpp","exllama","TinyChat"],["13.4 22.5 15.9 39.1","8.0 13.3 9.1 21.2","2.9 5.8 3.2 8.8","1.3 3.0 1.4 3.5"]),
    ("StarCoder-15.5B StableCode-3B Mistral-7B Falcon-7B",["AutoGPTQ","TinyChat"],["6 17","10 32","14 37","3 22"])]:
    table(11,"Figure 10(a)",[dict(method=m) for m in methods],list(zip(models(names),values)),hardware="Jetson Orin 64G",weight_bits="4" if names.startswith("Llama") else None,**throughput)
table(11,"Figure 10(b)",[dict(method="llama.cpp"),dict(method="TinyChat")],[(dict(model="Llama-2-7B"),"0.7 0.7")],hardware="Raspberry Pi 4",**throughput)
table(11,"Figure 10(b)",[dict(method="TinyChat")],[(dict(model="OPT-6.7B"),"0.7"),(dict(model="OPT-1.3B"),"3.0")],hardware="Raspberry Pi 4",**throughput)
coverage("Tables 1–10 including perplexity, text and multimodal tasks and throughput. Figures 5, 8(b), 9 and 10 transcribed from printed labels. No curve interpolation. Grid-only diagnostics, unsupported systems, remaining figures and narrative results not exhaustively captured.")
