# 2110.02861  Published as a conference paper at ICLR 2022

table(6, "Table 1", [
    {},
], [
    ({"method":"32-bit AdamW","model":"RoBERTa-Large","benchmark":"GLUE (Multiple)","protocol":"GLUE reference","metric":"Mean accuracy/correlation","direction":"higher"}, "88.9"),
    ({"method":"32-bit AdamW","model":"RoBERTa-Large","benchmark":"GLUE (Multiple)","protocol":"GLUE replication","metric":"Mean accuracy/correlation","direction":"higher"}, "88.6"),
    ({"method":"32-bit Adafactor","model":"RoBERTa-Large","benchmark":"GLUE (Multiple)","protocol":"GLUE replication","metric":"Mean accuracy/correlation","direction":"higher"}, "88.7"),
    ({"method":"8-bit AdamW","model":"RoBERTa-Large","benchmark":"GLUE (Multiple)","protocol":"GLUE replication","metric":"Mean accuracy/correlation","direction":"higher"}, "88.7"),
    ({"method":"32-bit Momentum","model":"ResNet-50","benchmark":"ImageNet-1k","protocol":"CLS reference","metric":"Accuracy","direction":"higher"}, "77.1"),
    ({"method":"32-bit Momentum","model":"ResNet-50","benchmark":"ImageNet-1k","protocol":"CLS replication","metric":"Accuracy","direction":"higher"}, "77.1"),
    ({"method":"8-bit Momentum","model":"ResNet-50","benchmark":"ImageNet-1k","protocol":"CLS replication","metric":"Accuracy","direction":"higher"}, "77.2"),
    ({"method":"32-bit Adam","model":"Transformer","benchmark":"WMT’14+16","protocol":"MT reference","metric":"BLEU","direction":"higher"}, "29.3"),
    ({"method":"32-bit Adam","model":"Transformer","benchmark":"WMT’14+16","protocol":"MT replication","metric":"BLEU","direction":"higher"}, "29.0"),
    ({"method":"32-bit Adafactor","model":"Transformer","benchmark":"WMT’14+16","protocol":"MT replication","metric":"BLEU","direction":"higher"}, "29.0"),
    ({"method":"8-bit Adam","model":"Transformer","benchmark":"WMT’14+16","protocol":"MT replication","metric":"BLEU","direction":"higher"}, "29.1"),
    ({"method":"32-bit Momentum","model":"ResNet-50","benchmark":"ImageNet-1k","protocol":"MoCo v2 reference","metric":"Accuracy","direction":"higher"}, "67.5"),
    ({"method":"32-bit Momentum","model":"ResNet-50","benchmark":"ImageNet-1k","protocol":"MoCo v2 replication","metric":"Accuracy","direction":"higher"}, "67.3"),
    ({"method":"8-bit Momentum","model":"ResNet-50","benchmark":"ImageNet-1k","protocol":"MoCo v2 replication","metric":"Accuracy","direction":"higher"}, "67.4"),
    ({"method":"32-bit Adam","model":"Transformer-1.5B","benchmark":"LM (Multiple)","protocol":"LM replication","metric":"Perplexity","direction":"lower"}, "9.0"),
    ({"method":"32-bit Adafactor","model":"Transformer-1.5B","benchmark":"LM (Multiple)","protocol":"LM replication","metric":"Perplexity","direction":"lower"}, "8.9"),
    ({"method":"8-bit Adam","model":"Transformer-1.5B","benchmark":"LM (Multiple)","protocol":"LM replication","metric":"Perplexity","direction":"lower"}, "9.0"),
    ({"method":"32-bit Adam","model":"GPT3-Medium","benchmark":"LM (Multiple)","protocol":"LM replication","metric":"Perplexity","direction":"lower"}, "10.62"),
    ({"method":"32-bit Adafactor","model":"GPT3-Medium","benchmark":"LM (Multiple)","protocol":"LM replication","metric":"Perplexity","direction":"lower"}, "10.68"),
    ({"method":"8-bit Adam","model":"GPT3-Medium","benchmark":"LM (Multiple)","protocol":"LM replication","metric":"Perplexity","direction":"lower"}, "10.62"),
    ({"method":"32-bit Adam","model":"RoBERTa-Base","benchmark":"Masked-LM (Multiple)","protocol":"Masked-LM replication","metric":"Reported masked-LM metric","direction":"lower"}, "3.49"),
    ({"method":"32-bit Adafactor","model":"RoBERTa-Base","benchmark":"Masked-LM (Multiple)","protocol":"Masked-LM replication","metric":"Reported masked-LM metric","direction":"lower"}, "3.59"),
    ({"method":"8-bit Adam","model":"RoBERTa-Base","benchmark":"Masked-LM (Multiple)","protocol":"Masked-LM replication","metric":"Reported masked-LM metric","direction":"lower"}, "3.48"),
],
    notes="Median performance. Bitwidth describes optimizer states.")

coverage("Table 1 includes all median performance results. For multiple datasets the task labels are retained. Memory, time, model capacity and ablations are omitted.")
