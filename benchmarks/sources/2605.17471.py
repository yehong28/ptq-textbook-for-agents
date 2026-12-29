# WinQ (2026)
ppl = dict(benchmark="WikiText-2",metric="perplexity",direction="lower")
def cols(settings):
    return [dict(c, model=m, weight_bits=w,activation_bits=a,protocol=f"W{w}A{a} panel") for m,w,a in settings for c in
        [ppl,dict(benchmark="Eight QA datasets",metric="average accuracy",shots="0",direction="higher")]]
fp = dict(method="FP Model",weight_bits=None,activation_bits=None)
table(7,"Table 1",cols([("LLaMA-1B", w,"16") for w in ["1","1.58","2","3","4"]]),[
    (fp, "9.6 58.5 9.6 58.5 9.6 58.5 9.6 58.5 9.6 58.5"),
    (dict(method="RTN (PTQ)"), "4.2e8 33.7 1.8e6 36.2 1.5e6 38.5 30.9 38.8 13.9 52.4"),
    (dict(method="GPTQ (PTQ)"), "3.3e8 32.7 4.6e4 32.8 3.3e2 36.8 68.6 41.1 13.4 52.8"),
    (dict(method="AWQ (PTQ)"), "- - - - 2.0e5 36.4 1.5e2 42.0 12.2 56.4"),
    (dict(method="SpinQuant (PTQ)"), "2.4e8 33.7 2.2e3 32.6 46.7 38.3 12.6 51.9 10.3 56.5"),
    (dict(method="ParetoQ"), "16.9 51.9 14.0 54.7 12.5 56.7 10.9 57.2 10.3 58.7"),
    (dict(method="WINQ"), "15.3 52.6 12.9 55.6 11.9 56.6 10.9 57.8 10.2 58.6"),
])
table(7,"Table 1",cols([("LLaMA-1B",w,"8") for w in ["1","1.58","2"]] + [("LLaMA-3B",w,"8") for w in ["1","1.58"]]),[
    (fp, "9.6 58.5 9.6 58.5 9.6 58.5 7.7 65.2 7.7 65.2"),
    (dict(method="RTN (PTQ)"), "4.7e8 33.7 1.8e6 36.2 1.5e6 36.1 7.3e7 33.7 7.9e5 33.2"),
    (dict(method="GPTQ (PTQ)"), "3.8e8 31.7 7.5e4 32.7 3.8e4 32.7 5.9e7 32.8 2.7e5 33.1"),
    (dict(method="SpinQuant (PTQ)"), "3.4e8 32.8 5.8e3 32.7 3.8e2 34.9 4.5e7 32.8 3.1e3 33.3"),
    (dict(method="ParetoQ"), "23.3 48.2 18.2 51.9 16.9 52.2 15.7 54.0 13.1 55.9"),
    (dict(method="WINQ"), "21.9 49.0 16.9 52.5 16.3 53.0 14.8 55.2 12.2 58.6"),
])
table(8,"Table 2",cols([(m,"1","8") for m in ["Qwen-1.7B","Qwen-0.6B"]]),[
    (fp, "16.2 58.1 16.2 58.1"),
    (dict(method="ParetoQ"), "46.5 42.2 64.0 41.2"),
    (dict(method="WINQ"), "45.6 42.2 61.9 41.4"),
])
table(8,"Table 2",cols([(m,"2","8") for m in ["Qwen-1.7B","Qwen-0.6B"]]),[
    (dict(method="ParetoQ"), "22.2 47.8 32.0 43.3"),
    (dict(method="WINQ"), "21.8 48.2 32.0 43.9"),
])
table(8,"Table 3",cols([(m,"1","4") for m in ["LLaMA-3-1B"]]),[
    (fp, "9.6 58.5"),
    (dict(method="QuEST"), "42.9 42.4"),
    (dict(method="WINQ w/ Hadamard transform"), "42.3 43.0"),
])
table(8,"Table 3",cols([(m,"2","4") for m in ["LLaMA-3-1B"]]),[
    (dict(method="QuEST"), "17.4 48.6"),
    (dict(method="WINQ w/ Hadamard transform"), "16.9 49.3"),
])
table(9, "Table 4", [dict(protocol=f"K={k}") for k in ["40K","60K","80K"]], [
    (dict(method="WINQ, α = 0.0"), "16.5 16.5 16.5"),
    (dict(method="WINQ, α = 0.2"), "15.6 15.5 15.5"),
    (dict(method="WINQ, α = 0.4"), "16.1 15.3 15.6"),
    (dict(method="WINQ, α = 0.6"), "16.2 15.5 15.8"),
    (dict(method="WINQ, α = 0.8"), "16.3 16.0 16.1"),
], model="LLaMA-3-1B", weight_bits="1", **ppl)
table(9, "Table 4", [ppl], [
    (dict(method="WINQ, σ = 0"), "16.0"),
    (dict(method="WINQ, σ = 0.0005"), "15.7"),
    (dict(method="WINQ, σ = 0.001"), "15.3"),
    (dict(method="WINQ, σ = 0.002"), "16.3"),
    (dict(method="WINQ, σ = 0.004"), "18.5"),
], model="LLaMA-3-1B", weight_bits="1", protocol="α=0.4, K=60K")
coverage("Main Tables 1–4. The repeated 16.2 and 58.1 Qwen FP scores are retained as printed. Excludes figures.")
