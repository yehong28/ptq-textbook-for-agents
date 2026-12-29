# GEAR. Remaining cache ratios averaged over models are separate from task accuracy.
methods=["FP16","Per-token Q.g = 64","KCVT Quant","KIVI g=64, nb=64","GEAR-L(KCVT) r=4","GEAR(KCVT) s=2%,r=4",
         "Per-token Q.g = 64","KIVI g=64, nb=64","GEAR-L(KIVI) r=4","GEAR(KIVI,g=64) s=2%,r=4"]
def rows(values,long=False):
    result=[]
    for i,(name,v) in enumerate(zip(methods,values)):
        if long and i==7:
            name="KIVI g=32, nb=128"
        if long and i==8:
            name="GEAR-L(KIVI,g=64) r=4"
        d=dict(method=name,kv_bits="16" if i==0 else "4" if i<6 else "2")
        if i in [1,3,6,7,9] or (long and i==8):
            d["group_size"]="32" if i==7 and long else "64"
        result.append((d,v))
    return result
memory=dict(metric="remaining KV size vs FP16",unit="%",direction="lower")
measure=dict(metric="accuracy",direction="higher")
models=["LLaMA3-8B","LLaMA2-13B","Mistral-7B"]
cols=[dict(memory,model=", ".join(models),benchmark="CoT suite average")]
cols.extend(dict(measure,model=m,benchmark=b) for m in models for b in ["GSM8k","AQuA","BBH"])
cols.append(dict(measure,model=", ".join(models),benchmark="CoT suite average"))
table(9,"Table 1",cols,rows(['100% 54.21 38.19 53.66 30.34 21.65 40.79 42.84 35.04 47.92 40.52',
 '34.2% 37.07 39.37 46.42 20.85 18.90 34.72 31.47 29.13 28.88 31.94',
 '27.1% 45.59 36.61 51.67 21.14 21.05 36.71 30.31 24.37 46.86 34.92',
 '34.2% 46.25 36.22 48.03 22.14 21.65 37.76 32.83 25.98 44.56 35.05',
 '29.0% 53.44 38.98 52.23 30.25 23.23 38.52 43.06 33.07 47.42 40.02',
 '31.0% 54.76 40.55 52.74 30.17 24.05 40.63 41.93 34.57 47.84 40.80',
 '21.7% 3.56 9.84 4.72 N.A. 10.54 N.A. N.A. 11.42 5.93 7.67',
 '21.7% 30.17 25.36 30.92 16.60 17.72 29.43 23.35 22.44 31.28 25.25',
 '23.6% 52.62 38.19 51.44 26.61 20.87 39.44 39.27 29.92 46.36 38.34',
 '27.6% 54.59 38.19 50.30 30.27 23.62 39.67 43.14 33.96 48.03 40.20']),shots="8",prompt="Chain of thought",protocol="256 generated tokens, answer extraction",
      notes="N.A. means severely degraded performance, not a numeric zero.")
cols=[dict(memory,benchmark="GSM8k",shots="5",model="7B and 8B average")]
cols.extend(dict(measure,model=m,benchmark="GSM8k",shots="5") for m in ["LLaMA2-7B","LLaMA3-8B"])
cols.extend(dict(metric="Rouge",benchmark="LongBench "+b,direction="higher") for b in ["QMSum","SAMSum","GovReport"])
cols.extend([dict(memory,benchmark="LongBench"),dict(benchmark="LongBench",metric="21-task average score",direction="higher")])
table(11,"Table 2",cols,rows(['100% 13.50 49.89 21.28 43.57 26.06 100% 26.82',
 '38.2% 10.54 45.64 20.91 39.15 28.50 31.6% 27.31',
 '27.1% 12.51 43.14 20.91 33.89 24.32 25.7% 26.06',
 '38.2% 13.41 48.37 20.81 40.98 26.86 31.6% 27.58',
 '30.4% 12.51 47.23 21.18 41.39 26.93 27.3% 27.65',
 '32.4% 13.19 49.43 21.28 41.32 26.97 29.3% 27.80',
 '25.7% 0.08 0.83 19.78 40.31 25.50 17.5% 27.69',
 '34.9% 12.74† 42.54 20.50† 42.71† 25.72 19.7% 27.83',
 '27.5% 12.63 47.01 20.69 42.35 26.67 19.1% 27.90',
 '31.5% 13.04 49.96 20.59 43.22 27.73 23.1% 25.48'],True),model="LLaMA2-7B",notes="Daggered results are quoted from other papers. Cache sizes are percentages of FP16.")
coverage("Both main-text tables including average cache sizes and all reported baselines. LongBench and GSM8k have different protocols. Other workload plots not transcribed.")
