# AAAC, main text. Methods are column blocks in the archive.
def cols(names,g):
    out=[]
    for m in names.split():
        if m in ("FP16","BF16","Full"):
            out.append(dict(method=m,weight_bits="16" if m!="Full" else None,activation_bits="16" if m!="Full" else None,format=m if m!="Full" else None))
            continue
        d=dict(method=m.split("/")[0],group_size=g,weight_bits="4",activation_bits="16")
        if "AAAC" in m:
            d.update(calibration="4 C4 sequences",training="3 outer and 10 inner iterations",notes="Selection granularity S="+(m.split("/")[1] if "/" in m else str(g)))
        elif m=="GPTQ":d.update(notes="Numbers quoted from Lin et al. (2024)",protocol=None,split=None)
        elif m in ("GPTVQ","OmniQ","SqLLM","QuIP#","QuIP#-FT"):
            d.update(notes="Numbers quoted from prior papers, g=128 in comparison caption. Individual grouping and evaluation settings unverified.",group_size=None,protocol=None,split=None)
        elif m=="AWQ":d.update(notes="Official AutoAWQ" if g=="128" else "Authors' own channel scaling implementation")
        out.append(d)
    return out
llama="LLaMA-1-7B LLaMA-1-13B LLaMA-2-7B LLaMA-2-13B"
preview="BF16 RTN IF4 AWQ AAAC"
def ppl(i,page,names,g,models,vals,avg,recovery):
    columns=cols(names,g)
    common=dict(benchmark="WikiText-2",metric="perplexity",direction="lower",split="test",protocol="Unfiltered corpus, nonoverlapping 2048-token segments, manual logit shifting")
    t="Table "+str(i)
    table(page,t,columns,[(dict(model=m),v) for m,v in zip(models.split(),vals)]+[(dict(model="Average"),avg)],**common)
    table(page,t,columns,[(dict(model="Average"),recovery)],**dict(common,metric="gap recovery vs RTN",direction="higher",unit="%"))
ppl(1,6,preview,"16","Llama-3.2-1B Llama-3.2-3B Llama-3.1-8B Qwen3.5-2B Qwen3.5-4B Qwen3.5-9B Qwen3.5-27B",['9.71 10.68 10.61 10.46 10.21',
 '7.77 8.19 8.13 8.11 7.99',
 '6.19 6.56 6.51 6.51 6.39',
 '12.06 13.21 12.70 12.56 12.37',
 '9.42 10.25 10.21 10.16 9.92',
 '8.51 9.11 9.38 8.91 8.56',
 '6.80 7.02 6.92 7.03 6.88'],"8.64 9.29 9.21 9.11 8.90","— — 12.3% 28.1% 59.2%")
ppl(2,7,"FP16 RTN AWQ AAAC/128 AAAC/16","128","Llama-3.2-3B Llama-3.1-8B Qwen2.5-0.5B Qwen2.5-7B Qwen2.5-14B",['7.81 8.49 8.26 8.16 8.10',
 '6.24 6.82 6.65 6.68 6.56',
 '13.07 15.54 15.01 14.47 14.27',
 '6.85 7.23 7.09 7.13 7.07',
 '5.29 5.78 5.69 5.65 5.60'],"7.85 8.77 8.54 8.42 8.32","— — 25.0% 38.0% 48.9%")
ppl(3,7,"FP16 RTN GPTQ AAAC/128 AAAC/16","128",llama,['5.68 5.96 5.85 5.82 5.76', '5.09 5.25 5.23 5.21 5.17', '5.47 5.72 5.69 5.62 5.58', '4.88 4.98 4.98 4.98 4.94'],"5.28 5.48 5.44 5.41 5.36","— — 20.0% 35.0% 60.0%")
ppl(4,8,"FP16 RTN OmniQ SqLLM GPTVQ QuIP# QuIP#-FT AAAC/16","128",llama,['5.68 5.96 5.77 5.77 5.96 5.83 5.76 5.76',
 '5.09 5.25 5.17 5.17 5.15 5.20 5.17 5.17',
 '5.47 5.72 5.58 5.57 5.62 5.66 5.56 5.58',
 '4.88 4.98 4.95 4.96 4.97 5.00 4.95 4.94'],"5.28 5.48 5.37 5.37 5.43 5.42 5.36 5.36","— — 55.0% 55.0% 25.0% 30.0% 60.0% 60.0%")
for i,(m,v) in enumerate(zip((llama+" Qwen3.5-4B Qwen3.5-9B Qwen3.5-27B").split(),['5.68 5.96 5.81 5.82 5.80',
 '5.09 5.25 5.20 5.21 5.18',
 '5.47 5.72 5.62 5.62 5.62',
 '4.88 4.98 4.97 4.98 4.98',
 '9.42 10.25 10.16 9.92 9.52',
 '8.51 9.11 8.91 8.56 8.67',
 '6.80 7.02 7.03 6.88 6.80'])):
    g="128" if i<4 else "16"
    table(8,"Table 5",cols("Full RTN AWQ AAAC AWQ+AAAC",g),[(dict(model=m),v)],benchmark="WikiText-2",metric="perplexity",direction="lower",split="test",protocol="2048-token nonoverlapping segments")
table(8,"Table 5",[dict(method=m) for m in "Full RTN AWQ AAAC AWQ+AAAC".split()],[
    (dict(metric="perplexity",direction="lower"),"6.55 6.90 6.81 6.71 6.65"),
    (dict(metric="gap recovery vs RTN",direction="higher",unit="%"),"— — 24.2% 53.3% 70.5%")],model="Average",benchmark="WikiText-2",notes="Average across groups 128 and 16")
rows=[]
for model,group in zip(["Qwen3.5-9B","Qwen3.5-27B"],[['78.1 77.3 77.3 77.3 77.6',
  '56.0 55.3 55.5 53.8 54.9',
  '79.9 79.2 80.0 80.0 80.0',
  '62.3 60.6 60.1 61.4 61.7',
  '43.4 42.1 40.5 44.2 44.2',
  '42.2 39.7 41.9 41.4 40.0',
  '47.9 47.4 49.0 48.6 48.9',
  '78.7 77.3 77.3 77.3 78.1'],
 ['83.4 83.0 83.2 83.2 83.2',
  '61.7 61.9 61.3 61.9 61.9',
  '82.1 82.3 82.2 81.8 82.5',
  '73.1 72.5 72.2 72.8 72.3',
  '52.5 53.7 51.3 52.0 51.6',
  '50.1 49.3 48.2 49.3 48.5',
  '57.6 55.7 57.4 56.1 57.4',
  '84.5 84.2 84.5 84.2 84.7']]):
    rows.extend((dict(model=model,benchmark=t),v) for t,v in zip("HellaSwag ARC-C PIQA BBH MuSR GPQA MATH MMLU".split(),group))
table(9,"Table 6",cols(preview,"16"),rows+[
    (dict(model="Average",benchmark="Average"),"64.59 63.84 63.87 64.08 64.21"),
    (dict(model="Average",benchmark="Average",metric="gap recovery vs RTN"),"— — 4.0% 32.0% 49.3%")],
    evaluator="lm-evaluation-harness",protocol="Default few-shot settings",metric="accuracy",direction="higher",unit="%")
coverage("Tables 1–6, including recovery rates, quoted comparators and grouped task averages. Figure and narrative values remain to check.")
