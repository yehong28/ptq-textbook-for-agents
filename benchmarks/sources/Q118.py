# Lexico: Extreme KV Cache Compression via Sparse Coding over Universal Dictionaries
llama = "Llama-3.1-8B-Instruct"
mistral = "Mistral-7B-Instruct-v0.3"
table(4, "Table 1", [dict(protocol="s="+s) for s in ["4","8","16","32"]], [
    (dict(format="N=1024"), "37 52 70 119"),
    (dict(format="N=4096"), "78 100 160 322"),
], method="Lexico",model=llama,hardware="A100 GPU",benchmark="Dictionary training",metric="time",direction="lower",unit="minutes")
table(4, "Table 2", [dict(method=m) for m in ["Lexico","Sparse Autoencoder","Random Dictionaries"]], [
    (dict(benchmark="WikiText-103"), ["0.17 ± 0.06","0.20 ± 0.05","0.27 ± 0.02"]),
    (dict(benchmark="CNN/DailyMail"), ["0.19 ± 0.05","0.22 ± 0.04","0.27 ± 0.02"]),
    (dict(benchmark="IMDB"), ["0.18 ± 0.05","0.22 ± 0.05","0.27 ± 0.02"]),
    (dict(benchmark="TweetEval"), ["0.18 ± 0.06","0.21 ± 0.05","0.27 ± 0.02"]),
], model=llama,split="test",protocol="Dictionary size 1024, s=32",training="WikiText-103",
   metric="relative reconstruction error",direction="lower")

def cfg(m,task):
    if m=="Full Cache":
        return dict(method=m,kv_bits="16",format="FP16")
    if m.startswith("KIVI"):
        return dict(method=m,kv_bits=m[-1],group_size="64" if task=="GSM" else "32",
                    protocol="Buffer 64" if task=="GSM" else "Buffer 128")
    return dict(method=m,protocol="Dictionary size 4096, buffer 128")
size = dict(metric="KV size relative to full cache",direction="lower",unit="%")
tasks = ["Qasper","QMSum","MultiNews","TREC","TriviaQA","SAMSum","LCC","RepoBench-P"]
longbench = [dict(benchmark="LongBench",**size)]+[dict(benchmark="LongBench "+b,metric="score",direction="higher") for b in tasks]
longbench.append(dict(benchmark="LongBench eight tasks",metric="average score",direction="higher"))
table(6, "Table 3", longbench, [
    (dict(model=llama,**cfg("Full Cache","LongBench")), "100 22.54 24.57 27.44 72.5 91.65 43.47 63.15 56.76 50.26"),
    (dict(model=llama,**cfg("KIVI-4","LongBench")), "33.2 22.83 23.72 27.95 71.0 90.39 44.25 62.93 55.48 49.78"),
    (dict(model=llama,**cfg("Lexico s=24","LongBench")), "30.6 21.68 24.25 27.20 72.5 91.58 42.93 62.92 56.51 49.95"),
    (dict(model=llama,**cfg("KIVI-2","LongBench")), "21.1 13.77 22.72 27.35 71.0 90.85 43.53 62.03 53.00 48.03"),
    (dict(model=llama,**cfg("Lexico s=16","LongBench")), "21.4 15.45 23.13 25.78 72.5 92.25 42.02 63.01 55.58 48.71"),
    (dict(model=llama,**cfg("Lexico s=8","LongBench")), "12.4 11.66 21.04 22.35 60.0 91.01 40.30 59.60 51.46 44.68"),
    (dict(model=mistral,**cfg("Full Cache","LongBench")), "100 41.58 25.69 27.76 76.0 88.59 47.58 59.37 60.60 53.40"),
    (dict(model=mistral,**cfg("KIVI-4","LongBench")), "33.2 40.37 24.51 27.75 74.0 88.36 47.56 58.49 58.31 52.42"),
    (dict(model=mistral,**cfg("Lexico s=24","LongBench")), "30.6 41.01 25.32 27.51 76.0 88.84 46.27 59.98 59.44 53.05"),
    (dict(model=mistral,**cfg("KIVI-2","LongBench")), "21.1 38.24 24.08 26.99 74.5 88.34 47.66 57.51 56.46 51.72"),
    (dict(model=mistral,**cfg("Lexico s=16","LongBench")), "21.4 40.34 24.97 26.36 76.0 89.31 45.84 59.31 59.50 52.70"),
    (dict(model=mistral,**cfg("Lexico s=8","LongBench")), "12.4 33.03 22.80 22.85 68.5 87.85 43.10 56.66 56.85 48.96"),
])
acc = dict(metric="accuracy",direction="higher",shots="5")
table(6, "Table 4", [dict(model="Llama 3.x 8B models",**size),dict(model="Llama-3-8B",**acc),dict(model=llama,**acc)], [
    (cfg("Full Cache","GSM"), "100 49.89 79.61"),
    (cfg("KIVI-4","GSM"), "38.2 49.13 78.17"),
    (cfg("Lexico s=24","GSM"), "36.9 48.29 76.88"),
    (cfg("KIVI-2","GSM"), "25.7 40.56 67.93"),
    (cfg("Lexico s=14","GSM"), "26.1 48.75 75.06"),
    (cfg("Lexico s=4","GSM"), "15.8 40.03 51.71"),
], benchmark="GSM8K")
table(6, "Table 4", [size,acc], [
    (cfg("Full Cache","GSM"), "100 48.60"),
    (cfg("KIVI-4","GSM"), "38.2 48.52"),
    (cfg("Lexico s=20","GSM"), "32.7 48.60"),
    (cfg("KIVI-2","GSM"), "25.7 42.91"),
    (cfg("Lexico s=10","GSM"), "22.0 44.35"),
    (cfg("Lexico s=4","GSM"), "15.8 39.20"),
], model=mistral,benchmark="GSM8K")
table(7, "Table 5", [dict(model=llama)], [
    (dict(benchmark="LongBench Qasper",metric="F1",protocol="s=1, buffer 862, KV size 25%"), "6.38"),
    (dict(benchmark="LongBench MultiNews",metric="ROUGE-L",protocol="s=1, buffer 503, KV size 25%"), "17.20"),
    (dict(benchmark="LongBench TREC",metric="accuracy",protocol="s=1, buffer 1232, KV size 25%"), "58.5"),
    (dict(benchmark="LongBench Qasper",metric="F1",protocol="s=4, buffer 724, KV size 25%"), "8.36"),
    (dict(benchmark="LongBench MultiNews",metric="ROUGE-L",protocol="s=4, buffer 423, KV size 25%"), "20.21"),
    (dict(benchmark="LongBench TREC",metric="accuracy",protocol="s=4, buffer 1035, KV size 25%"), "63.5"),
    (dict(benchmark="LongBench Qasper",metric="F1",protocol="s=8, buffer 517, KV size 25%"), "14.58"),
    (dict(benchmark="LongBench MultiNews",metric="ROUGE-L",protocol="s=8, buffer 302, KV size 25%"), "21.27"),
    (dict(benchmark="LongBench TREC",metric="accuracy",protocol="s=8, buffer 739, KV size 25%"), "65.0"),
    (dict(benchmark="LongBench Qasper",metric="F1",protocol="s=12, buffer 278, KV size 25%"), "17.84"),
    (dict(benchmark="LongBench MultiNews",metric="ROUGE-L",protocol="s=12, buffer 163, KV size 25%"), "22.81"),
    (dict(benchmark="LongBench TREC",metric="accuracy",protocol="s=12, buffer 398, KV size 25%"), "63.5"),
    (dict(benchmark="LongBench Qasper",metric="F1",protocol="s=16, buffer 0, KV size 25%"), "8.27"),
    (dict(benchmark="LongBench MultiNews",metric="ROUGE-L",protocol="s=16, buffer 0, KV size 25%"), "10.70"),
    (dict(benchmark="LongBench TREC",metric="accuracy",protocol="s=16, buffer 0, KV size 25%"), "54.5"),
], method="Lexico", direction="higher")
perf = dict(model=llama,benchmark="One new token across 32 layers",metric="latency",unit="ms",direction="lower")
table(8, "Table 6", [dict(method="Standard forward pass")],[({},"48.39")], **perf)
table(8, "Table 6", [dict(protocol="N="+d+", s="+s) for d in ["1024","4096"] for s in ["4","8","16","24"]], [
    (dict(method="Lexico forward pass"),"53.90 54.67 55.46 55.56 57.24 56.64 57.13 56.35"),
    (dict(method="Lexico OMP step"),"6.03 10.16 18.31 26.57 9.37 15.55 28.37 40.58"),
], **perf)
coverage("All main-body Tables 1–6, including uncertainty expressions, relative KV sizes, timing and buffer sweeps. KIVI group size and buffer differ between LongBench and GSM8K. Figures and appendix results excluded.")
