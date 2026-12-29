# Dialogue Without Limits: Constant-Sized KV Caches for Extended Response in LLMs
table(6,"Table 1",[dict(model=m) for m in ["Llama","Mistral","Phi4","Qwen"]],[
    (dict(method="H2O"), "68.5 80.0 61.5 63.8"),
    (dict(method="SnapKV"), "67.7 81.1 63.8 68.4"),
    (dict(method="MorphKV"), "69.5 81.1 64.7 64.9"),
    (dict(method="Full-Attention"), "66.5 81.3 62.9 66.2"),
],benchmark="LongWriter",metric="LLM judge score",evaluator="Mistral-Large-123B",direction="higher")
table(7,"Table 2",[dict(metric=m) for m in ["Completion rate","Accuracy Once","Accuracy Range","Accuracy Periodic","Accuracy Avg."]],[
    (dict(model="Llama",method="H2O"), "64 45 60 27 44"),
    (dict(model="Llama",method="SnapKV"), "64 50 55 26 44"),
    (dict(model="Llama",method="MorphKV"), "64 50 61 24 45"),
    (dict(model="Mistral",method="H2O"), "71.2 57 60 32 50"),
    (dict(model="Mistral",method="SnapKV"), "71 55 57 36 49"),
    (dict(model="Mistral",method="MorphKV"), "71.2 57 62 36 52"),
    (dict(model="Qwen",method="H2O"), "55 46 51 28 42"),
    (dict(model="Qwen",method="SnapKV"), "53 44 46 28 39"),
    (dict(model="Qwen",method="MorphKV"), "51 43 68 30 47"),
],benchmark="LongGenBench",unit="%",direction="higher")
table(8,"Table 3",[dict(benchmark="LongBench "+b) for b in "2wmqa drdr hpqa mnews mfqaen mfqazh musq nqa pcnt prt qsp qms sams tqa vcs".split()],[
    (dict(method="SnapKV",model="Llama"),"16.0 22.0 14.9 25.6 25.4 18.7 10.7 32.2 7.6 98.4 11.7 23.1 42.9 91.7 14.2"),
    (dict(method="MorphKV",model="Llama"),"14.9 22.5 15.9 26.6 25.7 19.9 10.7 31.9 7.5 97.8 11.9 23.6 42.9 91.5 15.2"),
    (dict(method="Full-Attention",model="Llama"),"16.5 30.0 16.7 26.8 27.4 20.1 11.4 32.0 6.9 97.7 13.2 23.6 43.7 91.6 16.1"),
    (dict(method="SnapKV",model="Mistral"),"26.6 23.7 40.5 26.0 48.8 41.3 18.3 25.6 2.5 88.6 31.0 23.8 41.9 86.3 13.5"),
    (dict(method="MorphKV",model="Mistral"),"26.7 23.9 40.8 26.6 48.4 43.0 16.7 26.7 3.0 85.9 30.9 23.6 42.3 86.3 13.7"),
    (dict(method="Full-Attention",model="Mistral"),"27.1 30.4 43.0 27.1 49.2 48.3 18.8 26.7 2.8 87.0 33.0 24.2 42.8 86.2 15.2"),
    (dict(method="SnapKV",model="Phi4"),"22.3 24.2 19.5 25.0 38.0 47.2 5.2 20.5 12.6 63.9 32.4 22.1 47.2 90.5 11.4"),
    (dict(method="MorphKV",model="Phi4"),"22.6 24.1 19.3 25.5 38.2 46.4 6.2 21.0 12.6 64.3 31.2 22.4 47.6 90.6 12.3"),
    (dict(method="Full-Attention",model="Phi4"),"22.2 29.0 19.6 25.9 38.2 48.9 6.0 20.7 11.6 63.3 33.3 22.9 48.2 90.4 13.4"),
],metric="Score",direction="higher")
table(9,"Table 5",[dict(method=m) for m in ["MorphKV","SnapKV","Full-Attention"]],[
    (dict(model="Llama3.1-8B Instruct"),"68 89 89"),
],benchmark="LongWriter",metric="Repetition rate (N=10)",direction="lower",unit="%")
coverage("Tables 1–3 and 5 covering cache selection and repetition. Omits runtime ratios and appendix ablations.")
