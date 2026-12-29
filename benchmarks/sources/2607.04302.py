# HiFA4
table(9,"Table 3",[dict(method=m,metric=k,unit=u) for k,u in [("Flip rate","%"),("Quant Hurts","samples")] for m in ["Direct HIF4","HiFA4"]],[
    (dict(benchmark="ARC-C (295)"), "7.46 1.69 11 4"),
    (dict(benchmark="TruthfulQA (817)"), "14.93 6.36 43 12"),
    (dict(benchmark="MMLU (14k)"), "16.26 8.16 1071 465"),
    (dict(benchmark="HellaSwag (10k)"), "9.02 4.75 516 233"),
],model="Qwen3-8B",direction="lower")
table(11,"Table 4",[dict(method=m) for m in ["BF16","Direct HIF4","HiFA4"]],[
    (dict(metric="Retrieval",protocol="4K, 16K, 40K",direction="higher"), "100 100 100"),
    (dict(metric="Attention relative L2",protocol="4K"),"0 51.5 12.5"),
    (dict(metric="Attention relative L2",protocol="16K"),"0 55.0 12.8"),
    (dict(metric="Attention relative L2",protocol="40K"),"0 63.1 ∼12"),
],benchmark="Needle-in-a-haystack",model="Qwen3-8B",unit="%",direction="lower")
table(11,"Table 5",[dict(benchmark=b) for b in ["MMLU","ARC","TruthfulQA","HellaSwag"]],[
    (dict(model="Qwen3-8B",method="BF16"), ".714 .885 .704 .865"),
    (dict(model="Qwen3-8B",method="HiFA4",protocol="Strong"), ".706 .885 .725 .857"),
    (dict(model="Gemma2-9B",method="BF16"), ".675 .892 .422 .603"),
    (dict(model="Gemma2-9B",method="HiFA4",protocol="Mild α=0.25"), ".672 .885 .453 .588"),
    (dict(model="LLaMA3.1-8B",method="BF16"), ".610 .803 .438 .547"),
    (dict(model="LLaMA3.1-8B",method="HiFA4",protocol="Bypass"), ".607 .773 .426 .519"),
    (dict(model="Mistral-7B",method="BF16"), ".586 .800 .518 .706"),
    (dict(model="Mistral-7B",method="HiFA4",protocol="Bypass"), ".588 .790 .523 .701"),
    (dict(model="Phi-4B",method="BF16"), ".663 .837 .524 .726"),
    (dict(model="Phi-4B",method="HiFA4",protocol="Bypass"), ".656 .841 .503 .720"),
],metric="accuracy",direction="higher")
table(12,"Table 6",[dict(metric=k) for k in ["Accuracy","Flips vs BF16","Quant Hurts","Quant Helps"]]+[dict(metric="∆Hu",unit="%")],[
    (dict(method="BF16", model="LLaMA3.1-8B", benchmark="MMLU"), ".6098 — — — —"),
    (dict(method="Direct HIF4", model="LLaMA3.1-8B", benchmark="MMLU"), ".5769 2073 976 514 —"),
    (dict(method="HiFA4", model="LLaMA3.1-8B", benchmark="MMLU"), ".6070 1279 468 429 −52.0"),
    (dict(method="BF16", model="LLaMA3.1-8B", benchmark="HellaSwag"), ".5466 — — — —"),
    (dict(method="Direct HIF4", model="LLaMA3.1-8B", benchmark="HellaSwag"), ".4883 2539 1215 630 —"),
    (dict(method="HiFA4", model="LLaMA3.1-8B", benchmark="HellaSwag"), ".5190 1674 745 468 −38.7"),
    (dict(method="BF16", model="Mistral-7B", benchmark="MMLU"), ".5857 — — — —"),
    (dict(method="Direct HIF4", model="Mistral-7B", benchmark="MMLU"), ".5819 1957 696 642 —"),
    (dict(method="HiFA4", model="Mistral-7B", benchmark="MMLU"), ".5875 1282 408 433 −41.4"),
    (dict(method="BF16", model="Mistral-7B", benchmark="HellaSwag"), ".7062 — — — —"),
    (dict(method="Direct HIF4", model="Mistral-7B", benchmark="HellaSwag"), ".6808 1213 614 359 —"),
    (dict(method="HiFA4", model="Mistral-7B", benchmark="HellaSwag"), ".7009 821 355 301 −42.2"),
    (dict(method="BF16", model="Phi-4B", benchmark="MMLU"), ".6629 — — — —"),
    (dict(method="Direct HIF4", model="Phi-4B", benchmark="MMLU"), ".6355 2113 943 558 —"),
    (dict(method="HiFA4", model="Phi-4B", benchmark="MMLU"), ".6560 1246 493 397 −47.7"),
    (dict(method="BF16", model="Phi-4B", benchmark="HellaSwag"), ".7260 — — — —"),
    (dict(method="Direct HIF4", model="Phi-4B", benchmark="HellaSwag"), ".7124 1374 632 496 —"),
    (dict(method="HiFA4", model="Phi-4B", benchmark="HellaSwag"), ".7196 842 369 305 −41.6"),
],protocol="Bypass models, full benchmark sets")
table(13,"Table 7",[dict(benchmark=b,metric=m) for b in ["MMLU","HellaSwag","ARC","TruthfulQA"] for m in ["Flips","Quant Hurts"]],[
    (dict(method="A. Direct HIF4"), "2283 1071 906 516 22 11 122 43"),
    (dict(method="B. +Q-Mean"), "1595 693 601 319 13 6 89 29"),
    (dict(method="C. +Smooth-QK"), "1279 536 541 301 11 5 50 11"),
    (dict(method="D. +P-Reordering"), "1476 601 553 271 13 7 87 29"),
    (dict(method="E. Both (HiFA4)"), "1146 465 477 233 5 4 52 12"),
],model="Qwen3-8B",unit="samples",direction="lower",notes="All but the Direct HIF4 baseline include Q-Mean.")
coverage("Tables 3–7 decision metrics, retrieval, relative error and accuracy. No hardware latency is inferred from scheduling projections. Excludes outlier and calibration diagnostics.")
