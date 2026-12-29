# 1-bit Adam: Communication Efficient Large-Scale Training with Adam’s Convergence Speed
table(8,"Table 3",[dict(benchmark=k) for k in "RTE MRPC CoLA SST-2 QNLI QQP MNLI-m MNLI-mm".split()],[
    (dict(model="BERT-Base",method="Original"), "66.4 84.8 52.1 93.5 90.5 89.2 84.6 83.4"),
    (dict(model="BERT-Base",method="BertAdam (uncompressed)"), "68.2 84.8 56.8 91.8 90.9 90.9 83.6 83.5"),
    (dict(model="BERT-Base",method="1-bit Adam"), "69.0 84.8 55.6 91.6 90.8 90.9 83.6 83.9"),
    (dict(model="BERT-Large",method="Original"), "70.1 85.4 60.5 94.9 92.7 89.3 86.7 85.9"),
    (dict(model="BERT-Large",method="BertAdam (uncompressed)"), "70.3 86.0 60.3 93.1 92.2 91.4 86.1 86.2"),
    (dict(model="BERT-Large",method="1-bit Adam"), "70.4 86.1 62.0 93.8 91.9 91.5 85.7 85.4"),
],split="development",metric="GLUE score",direction="higher",protocol="Median over 10 runs. Original baseline from Devlin et al. (2019).")
table(8,"Section 7.1, Figure 4b discussion",[{}],[(dict(method="Adam"),"174.3"),(dict(method="1-bit Adam"),"51.5")],
    model="BERT-Large",benchmark="Pre-training",metric="Training time",unit="hours",direction="lower",
    protocol="Sequence length 128, batch size 4K",hardware="64 GPUs on Ethernet")
coverage("Table 3 and the training durations in Section 7.1. Excludes communication profiling and throughput charts.")
