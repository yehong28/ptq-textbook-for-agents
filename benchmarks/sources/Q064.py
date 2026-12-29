# Get More with LESS: Synthesizing Recurrence with KV Cache Compression for Efficient LLM Inference
sizes = ["2%","5%","10%"]
table(6, "Table 1", [dict(protocol="Sparsity "+s) for s in sizes], [
    (dict(model="Llama 2", notes="Maximum length 4096"), "80 204 408"),
    (dict(model="Falcon", notes="Maximum length 2048"), "40 102 204"),
], benchmark="Sparse cache budget", method="Sparse token allocation", metric="token count", unit="tokens")

ppl = dict(model="Llama 2 7B", metric="word perplexity", direction="lower")
test = [dict(protocol="H2O test sparsity "+s) for s in sizes]
table(7, "Table 2", test, [
    (dict(method="FULL CACHE"), "8.791 8.791 8.791"),
    (dict(method="BASELINE"), "13.333 9.863 9.295"),
    (dict(method="BASELINE+"), "12.718 9.842 9.288"),
    (dict(method="H2O+PERFORMER"), "13.332 9.863 9.296"),
    (dict(method="LESS (2%)"), "10.745 9.658 9.261"),
    (dict(method="LESS (5%)"), "11.321 9.657 9.239"),
    (dict(method="LESS (10%)"), "14.577 9.693 9.230"),
], benchmark="WikiText", **ppl)
table(7, "Table 2", test, [
    (dict(method="FULL CACHE"), "23.787 23.787 23.787"),
    (dict(method="BASELINE"), "37.013 27.939 25.451"),
    (dict(method="BASELINE+"), "35.832 27.829 25.429"),
    (dict(method="H2O+PERFORMER"), "36.996 27.938 25.451"),
    (dict(method="LESS (2%)"), "32.157 27.887 26.322"),
    (dict(method="LESS (5%)"), "33.195 27.089 25.979"),
    (dict(method="LESS (10%)"), "41.204 27.201 25.134"),
], benchmark="PG-19", **ppl)
table(7, "Table 3", [
    dict(benchmark="WikiText", metric="word perplexity", direction="lower"),
    dict(benchmark="MuTual", metric="R@1", shots="16", direction="higher"),
    dict(benchmark="BoolQ", metric="accuracy", shots="10", direction="higher"),
], [
    (dict(method="FULL CACHE"), "8.79 55.08 80.40"),
    (dict(method="BASELINE"), "10.66 53.50 77.28"),
    (dict(method="BASELINE+"), "10.64 53.27 77.46"),
    (dict(method="LESS (5%)"), "10.12 54.51 78.65"),
], model="Llama 2 7B", protocol="5% Λ-masking")
metrics = ["ROUGE-1","ROUGE-2","ROUGE-L"]
summaries = [dict(benchmark=b,metric=m) for b in ["CNN/DailyMail","XSum"] for m in metrics]
table(7, "Table 4", summaries, [
    (dict(method="FULL CACHE"), "27.55 9.96 25.80 33.14 13.05 27.33"),
    (dict(method="BASELINE"), "23.57 7.35 22.04 33.09 13.09 27.44"),
    (dict(method="BASELINE+"), "23.40 7.31 21.88 33.09 13.06 27.41"),
    (dict(method="LESS (2%)"), "25.27 7.76 23.64 33.40 12.98 27.41"),
    (dict(method="LESS (5%)"), "24.45 7.70 22.87 33.15 13.02 27.39"),
], model="Llama 2 13B", shots="5", protocol="H2O, 408 sparse tokens, 10%", direction="higher")
table(7, "Table 4", summaries, [
    (dict(method="FULL CACHE"), "25.92 8.52 24.15 27.17 8.83 22.67"),
    (dict(method="BASELINE"), "21.26 5.95 19.73 24.50 7.65 20.50"),
    (dict(method="BASELINE+"), "21.31 6.16 19.75 24.55 7.66 20.56"),
    (dict(method="LESS (5%)"), "23.00 6.28 21.28 24.94 8.17 20.94"),
    (dict(method="LESS (10%)"), "23.22 6.37 21.53 25.21 8.28 21.17"),
], model="Falcon 7B", shots="3", protocol="H2O, 408 sparse tokens, 20%", direction="higher")
cols = [dict(metric=m,**d) for d in test[1:] for m in metrics]
table(8, "Table 5", cols, [
    (dict(method="FULL CACHE"), "23.79 6.87 21.35 23.79 6.87 21.35"),
    (dict(method="BASELINE"), "13.38 3.25 12.25 19.44 4.97 17.73"),
    (dict(method="BASELINE+"), "13.58 3.32 12.41 19.44 4.96 17.72"),
    (dict(method="LESS (2%)"), "15.31 3.73 14.03 20.32 5.24 18.51"),
    (dict(method="LESS (5%)"), "15.42 3.80 14.14 20.55 5.29 18.70"),
], model="Llama 2 7B", benchmark="MultiNews", shots="1", direction="higher")
table(8, "Table 5", cols, [
    (dict(method="FULL CACHE"), "26.25 9.34 24.40 26.25 9.34 24.40"),
    (dict(method="BASELINE"), "18.18 4.92 16.89 20.04 6.09 18.66"),
    (dict(method="BASELINE+"), "18.24 4.91 16.85 20.15 6.21 18.73"),
    (dict(method="LESS (2%)"), "18.71 5.40 17.34 20.76 6.40 19.32"),
    (dict(method="LESS (5%)"), "19.21 5.44 17.80 22.29 6.85 20.69"),
], model="Llama 2 7B", benchmark="CNN/DailyMail", shots="5", direction="higher")
table(8, "Table 5", cols, [
    (dict(method="FULL CACHE"), "30.65 11.11 25.40 30.65 11.11 25.40"),
    (dict(method="BASELINE"), "29.03 10.77 24.28 30.68 11.54 25.58"),
    (dict(method="BASELINE+"), "28.94 10.78 24.15 30.64 11.49 25.59"),
    (dict(method="LESS (2%)"), "30.72 11.53 25.57 30.34 10.98 25.31"),
    (dict(method="LESS (5%)"), "30.03 11.19 25.03 30.82 11.17 25.56"),
], model="Llama 2 7B", benchmark="XSum", shots="5", direction="higher")
lat = dict(metric="latency", direction="lower", unit="s")
speed = dict(metric="throughput", direction="higher", unit="tokens/s")
table(9, "Table 6", [dict(method=m) for m in ["FULL CACHE","BASELINE+","LESS (5%)"]], [
    (dict(model="Llama 2 13B",protocol="5000+5000, batch 4",**lat), "257.3 185.2 204.7"),
    (dict(model="Llama 2 7B",protocol="2048+2048, batch 24",**lat), "116.7 78.3 95.1"),
    (dict(model="Llama 2 7B",protocol="2048+2048, batch 24",**speed), "421.2 627.7 516.9"),
    (dict(model="Llama 2 7B",protocol="2048+2048, batch 64",**speed), "OOM 819.2 699.2"),
], benchmark="Generation", hardware="A100 GPU")
coverage("Main-body Tables 1–6. Table 1 records budgets. Table 5 uses the CNN/DailyMail row label. Test sparsity is separate from the LESS method label. No bit widths assigned to sparse policies. Figures and appendix results excluded.")
