# Q330 | QLoRA: Efficient Finetuning of Quantized LLMs

table(
    6, "Table 2",
    [
        {"benchmark": "Pile Common Crawl","metric": "Mean perplexity","direction": "lower"},
    ],
    [
        ({"method": "Int4", "format": "Int4"}, "34.34"),
        ({"method": "Float4 (E2M1)", "format": "Float4 (E2M1)"}, "31.07"),
        ({"method": "Float4 (E3M0)", "format": "Float4 (E3M0)"}, "29.48"),
        ({"method": "NFloat4 + DQ", "format": "NFloat4 + DQ"}, "27.41"),
    ],
    model="OPT, BLOOM, LLaMA and Pythia (125M to 13B, Table 2 caption)",
    weight_bits="4",
)

table(
    6, "Table 3",
    [
        {"training": "Alpaca","model": "LLaMA 7B"},
        {"training": "FLAN v2","model": "LLaMA 7B"},
        {"training": "Alpaca","model": "LLaMA 13B"},
        {"training": "FLAN v2","model": "LLaMA 13B"},
        {"training": "Alpaca","model": "LLaMA 33B"},
        {"training": "FLAN v2","model": "LLaMA 33B"},
        {"training": "Alpaca","model": "LLaMA 65B"},
        {"training": "FLAN v2","model": "LLaMA 65B"},
        {"model": "LLaMA 7B–65B","training": "Alpaca and FLAN v2","metric": "Mean 5-shot MMLU accuracy"},
    ],
    [
        ({"method": "LoRA","format": "BFloat16","weight_bits":"16"}, "38.4 45.6 47.2 50.6 57.7 60.5 61.8 62.5 53.0"),
        ({"method": "QLoRA","format": "Float4","weight_bits":"4"}, "37.2 44.0 47.3 50.0 55.9 58.5 61.3 63.3 52.2"),
        ({"method": "QLoRA","format": "NFloat4 + DQ","weight_bits":"4"}, "39.0 44.5 47.5 50.7 57.3 59.2 61.8 63.9 53.1"),
    ],
    benchmark="MMLU",
    metric="Accuracy",
    direction="higher",
    shots="5",
    split="test",
)

def tuned(dataset):
    return dict(method="QLoRA", weight_bits="4", format="NF4 + DQ",
                training=dataset + ", supervised cross-entropy with paged optimizers (§5.1)")

def chatbot(name):
    if name.startswith("Guanaco"):
        return dict(model=name, **tuned("OASST1"))
    return dict(model=name, method=name)

table(2, "Table 1", [
    dict(metric="Size", unit="GB", direction="lower", benchmark="Model size"),
    dict(metric="Elo", benchmark="Vicuna", direction="higher", evaluator="GPT-4",
         protocol="Mean over 10,000 initial orderings. ± denotes 95% CI.")
], [(chatbot(name), [size, elo]) for name,size,elo in [
    ("GPT-4","-","1348 ± 1"), ("Guanaco 65B","41","1022 ± 1"),
    ("Guanaco 33B","21","992 ± 1"), ("Vicuna 13B","26","974 ± 1"),
    ("ChatGPT","-","966 ± 1"), ("Guanaco 13B","10","916 ± 1"),
    ("Bard","-","902 ± 1"), ("Guanaco 7B","6","879 ± 1")
]], notes="Guanaco 13B has Elo 913 in Table 6. Guanaco 7B is listed at 5 GB in Table 4.")

chat_rows=[
    (chatbot("GPT-4"), "- 119.4 110.1 114.5 2.6"),
    (chatbot("Bard"), "- 93.2 96.4 94.8 4.1"),
    (chatbot("Guanaco 65B"), "41 96.7 101.9 99.3 4.4"),
    (dict(model="LLaMA 65B", **tuned("Alpaca")), "41 63.0 77.9 70.7 4.3"),
    (dict(model="LLaMA 65B", **tuned("FLAN v2")), "41 37.0 59.6 48.4 4.6"),
    (chatbot("Guanaco 33B"), "21 96.5 99.2 97.8 4.4"),
    (dict(**chatbot("Open Assistant 33B"),weight_bits="16"), "66 73.4 85.7 78.1 5.3"),
    (dict(model="LLaMA 33B", **tuned("Alpaca")), "21 67.2 79.7 73.6 4.2"),
    (dict(model="LLaMA 33B", **tuned("FLAN v2")), "21 26.3 49.7 38.0 3.9"),
    (dict(**chatbot("Vicuna 13B"),weight_bits="16"), "26 91.2 98.7 94.9 4.5"),
    (chatbot("Guanaco 13B"), "10 87.3 93.4 90.4 5.2"),
    (dict(model="LLaMA 13B", **tuned("Alpaca")), "10 63.8 76.7 69.4 4.2"),
    (dict(model="LLaMA 13B", **tuned("HH-RLHF")), "10 55.5 69.1 62.5 4.7"),
    (dict(model="LLaMA 13B", **tuned("Unnatural Instr.")), "10 50.6 69.8 60.5 4.2"),
    (dict(model="LLaMA 13B", **tuned("Chip2")), "10 49.2 69.3 59.5 4.7"),
    (dict(model="LLaMA 13B", **tuned("Longform")), "10 44.9 62.0 53.6 5.2"),
    (dict(model="LLaMA 13B", **tuned("Self-Instruct")), "10 38.0 60.5 49.1 4.6"),
    (dict(model="LLaMA 13B", **tuned("FLAN v2")), "10 32.4 61.2 47.0 3.6"),
    (dict(**chatbot("Guanaco 7B"),notes="Table 1 reports 6 GB."), "5 84.1 89.8 87.0 5.4"),
    (dict(model="LLaMA 7B", **tuned("Alpaca")), "5 57.3 71.2 64.4 5.0"),
    (dict(model="LLaMA 7B", **tuned("FLAN v2")), "5 33.3 56.1 44.8 4.0")
]
table(8,"Table 4",[dict(benchmark="Model memory",metric="Memory",unit="GB",direction="lower")]+[
    dict(benchmark="Vicuna",shots="0",evaluator="GPT-4",metric=m,unit="%",direction=d,
         protocol="Score relative to ChatGPT. The first two scores use different response orderings.")
    for m,d in [("ChatGPT vs Sys","higher"),("Sys vs ChatGPT","higher"),("Mean","higher"),("95% CI",None)]
],chat_rows)

table(8,"Table 5",[dict(model="LLaMA "+s) for s in ("7B","13B","33B","65B")],[
    (dict(method="LLaMA no tuning"),"35.1 46.9 57.8 63.4"),
    (tuned("Self-Instruct"),"36.4 33.3 53.0 56.7"),
    (tuned("Longform"),"32.1 43.2 56.6 59.7"),
    (tuned("Chip2"),"34.5 41.6 53.6 59.8"),
    (tuned("HH-RLHF"),"34.9 44.6 55.8 60.1"),
    (tuned("Unnatural Instruct"),"41.9 48.1 57.3 61.3"),
    (tuned("Guanaco (OASST1)"),"36.6 46.4 57.0 62.2"),
    (tuned("Alpaca"),"38.8 47.8 57.3 62.5"),
    (tuned("FLAN v2"),"44.5 51.4 59.2 63.9")
],benchmark="MMLU",shots="5",split="test",metric="Accuracy",direction="higher")

table(9,"Table 6",[
    dict(benchmark=b,evaluator=e,prompt=p,metric=m,direction=d)
    for b,e,p in [("Vicuna","Human raters","80 prompts"),("Vicuna","GPT-4","80 prompts"),
                  ("Open Assistant","GPT-4","953 prompts")]
    for m,d in [("Elo","higher"),("Rank","lower")]
]+[dict(benchmark="Vicuna and Open Assistant",metric="Median Rank",direction="lower")],[
    (chatbot("GPT-4"),"1176 1 1348 1 1294 1 1"),
    (chatbot("Guanaco-65B"),"1023 2 1022 2 1008 3 2"),
    (chatbot("Guanaco-33B"),"1009 4 992 3 1002 4 4"),
    (chatbot("ChatGPT-3.5 Turbo"),"916 7 966 5 1015 2 5"),
    (chatbot("Vicuna-13B"),"984 5 974 4 936 5 5"),
    (dict(**chatbot("Guanaco-13B"), notes="Table 1 reports 916 ± 1 on Vicuna judged by GPT-4."),"975 6 913 6 885 6 6"),
    (chatbot("Guanaco-7B"),"1010 3 879 8 860 7 7"),
    (chatbot("Bard"),"909 8 902 7 - - 8")
],protocol="Pairwise response tournament")
coverage("Tables 1–6. Table 1 and Tables 4 and 6 disagree on size or Elo for two Guanaco variants. Preserve both. Figures, remaining prose and appendix results are outside this extraction.")
