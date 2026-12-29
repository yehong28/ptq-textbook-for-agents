# TernaryBERT (2020)
def run(name, bits):
    d = dict(method=name, model="TinyBERT" if "TinyBERT" in name else "BERT", format=bits)
    if bits != "PQ":
        w, e, a = bits.split("-")
        d.update(weight_bits=w, activation_bits=a, mixed_precision="Word embedding " + e + " bits")
    return d


size = dict(benchmark="Model storage", metric="size", unit="MB", direction="lower")
comp = dict(benchmark="Model storage", metric="compression", unit="×", direction="higher")
mnli = [dict(benchmark=b, metric="accuracy") for b in ["MNLI-m", "MNLI-mm"]]
cola = dict(benchmark="CoLA", metric="Matthews correlation")
mrpc = [dict(benchmark="MRPC", metric=m) for m in ("F1", "accuracy")]
rte = dict(benchmark="RTE", metric="accuracy")
glue = [size, comp] + mnli + [dict(benchmark="QQP", metric=m) for m in ("F1", "accuracy")]
glue += [dict(benchmark=b, metric="accuracy") for b in ("QNLI", "SST-2")] + [cola]
glue += [dict(benchmark="STS-B", metric="correlation " + i, notes="Two entries printed. §4.1 names only Spearman.") for i in ("1", "2")]
glue += mrpc + [rte]
table(6, "Table 1", glue, [
    (run("BERT", "32-32-32"), "418 1 84.5 84.9 87.5 90.9 92.0 93.1 58.1 89.8 89.4 90.6 86.5 71.1"),
    (run("TinyBERT", "32-32-32"), "258 1.6 84.5 84.5 88.0 91.1 91.1 93.0 54.1 89.8 89.6 91.0 87.3 71.8"),
    (run("Q-BERT", "2-8-8"), "43 9.7 76.6 77.0 - - - 84.6 - - - - - -"),
    (run("Q2BERT", "2-8-8"), "43 9.7 47.2 47.3 67.0 75.9 61.3 80.6 0 4.4 4.7 81.2 68.4 52.7"),
    (run("TernaryBERTTWN (ours)", "2-2-8"), "28 14.9 83.3 83.3 86.7 90.1 91.1 92.8 55.7 87.9 87.7 91.2 87.5 72.9"),
    (run("TernaryBERTLAT (ours)", "2-2-8"), "28 14.9 83.5 83.4 86.6 90.1 91.5 92.5 54.3 87.9 87.6 91.1 87.0 72.2"),
    (run("TernaryTinyBERTTWN (ours)", "2-2-8"), "18 23.2 83.4 83.8 87.2 90.5 89.9 93.0 53.0 86.9 86.5 91.5 88.0 71.8"),
    (run("Q-BERT", "8-8-8"), "106 3.9 83.9 83.8 - - - 92.9 - - - - - -"),
    (run("Q8BERT", "8-8-8"), "106 3.9 - - 88.0 - 90.6 92.2 58.5 89.0 - 89.6 - 68.8"),
    (run("8-bit BERT (ours)", "8-8-8"), "106 3.9 84.2 84.7 87.1 90.5 91.8 93.7 60.6 89.7 89.3 90.8 87.3 71.8"),
    (run("8-bit TinyBERT (ours)", "8-8-8"), "65 6.4 84.4 84.6 87.9 91.0 91.0 93.3 54.7 90.0 89.4 91.2 87.5 72.2"),
], split="development", direction="higher")
table(6, "Table 2", glue + [dict(benchmark="GLUE", metric="score")], [
    (run("BERT", "32-32-32"), "418 1 84.3 83.4 71.8 89.6 90.5 93.4 52.0 86.7 85.2 87.6 82.6 69.7 78.2"),
    (run("TernaryBERTTWN", "2-2-32"), "28 14.9 83.1 82.5 71.0 88.6 90.2 93.4 50.1 84.7 83.1 86.9 81.7 68.9 77.3"),
    (run("TernaryBERTTWN", "2-2-8"), "28 14.9 83.0 82.2 70.4 88.4 90.0 92.9 47.8 84.3 82.7 87.5 82.6 68.4 76.9"),
    (run("TernaryTinyBERTTWN", "2-2-8"), "18 23.2 83.8 82.7 71.0 88.8 89.2 92.8 48.1 81.9 80.3 86.9 82.2 68.6 76.6"),
    (run("8-bit BERT", "8-8-8"), "106 3.9 84.2 83.5 71.6 89.3 90.5 93.1 51.6 86.3 85.0 87.3 83.1 68.9 77.9"),
    (run("8-bit TinyBERT", "8-8-8"), "65 6.4 84.2 83.2 71.5 89.0 90.4 93.0 50.7 84.8 83.4 87.4 82.8 69.7 77.7"),
], split="test", direction="higher")
squad = [dict(benchmark="SQuAD", benchmark_version=version, metric=m) for version in ("v1.1", "v2.0") for m in ("EM", "F1")]
table(7, "Table 3", [size] + squad, [
    (run("BERT", "32-32-32"), "418 81.5 88.7 74.5 77.7"),
    (run("Q-BERT", "2-8-8"), "43 69.7 79.6 - -"),
    (run("Q2BERT", "2-8-8"), "43 - - 50.1 50.1"),
    (run("TernaryBERTTWN", "2-2-8"), "28 79.9 87.4 73.1 76.4"),
    (run("TernaryBERTLAT", "2-2-8"), "28 80.1 87.5 73.3 76.6"),
], split="development", direction="higher")
tw = dict(model="BERT", method="TernaryBERTTWN", direction="higher")
table(7, "Table 4", mnli, [
    (dict(protocol="Layer-wise embedding, layer-wise weights"), "83.0 83.0"),
    (dict(protocol="Layer-wise embedding, row-wise weights"), "82.9 82.9"),
    (dict(protocol="Row-wise embedding, layer-wise weights"), "83.3 83.3"),
    (dict(protocol="Row-wise embedding, row-wise weights"), "83.2 82.9"),
], split="development", **tw)
table(8, "Table 5", squad[:2], [
    (dict(protocol="Symmetric activation"), "79.0 86.9"),
    (dict(protocol="Min-max activation"), "79.9 87.4"),
], weight_bits="2", activation_bits="8", format="2-2-8", **tw)
table(8, "Table 6", mnli + [cola, rte] + squad[:2], [
    (dict(training="TernaryBERT"), "83.3 83.3 55.7 72.9 79.9 87.4"),
    (dict(training="-Trm"), "82.9 83.3 52.7 69.0 76.6 84.9"),
    (dict(training="-Trm-logits"), "80.8 81.1 45.4 56.3 74.3 83.2"),
], **tw)
table(8, "Table 7", [cola] + mrpc + [rte], [
    (dict(training="TernaryBERT"), "55.7 91.2 87.5 72.9"),
    (dict(training="-Data augmentation"), "50.7 91.0 87.5 68.2"),
    (dict(training="-Initialization"), "46.0 91.0 87.2 66.4"),
], model="BERT", method="TernaryBERT", direction="higher")
table(8, "Table 8", [size, dict(benchmark="MNLI-m", metric="accuracy", unit="%", direction="higher")], [
    (dict(run("DistilBERT", "32-32-32"), model="DistilBERT"), "250 81.6"),
    (dict(run("TinyBERT-4L", "32-32-32"), model="TinyBERT-4L"), "55 82.8"),
    (dict(run("ALBERT-E64", "32-32-32"), model="ALBERT-E64"), "38 80.8"),
    (dict(run("ALBERT-E128", "32-32-32"), model="ALBERT-E128"), "45 81.6"),
    (dict(run("ALBERT-E256", "32-32-32"), model="ALBERT-E256"), "62 81.5"),
    (dict(run("ALBERT-E768", "32-32-32"), model="ALBERT-E768"), "120 82.0"),
    (dict(run("LayerDrop-6L", "32-32-32"), model="LayerDrop-6L"), "328 82.9"),
    (dict(run("LayerDrop-3L", "32-32-32"), model="LayerDrop-3L"), "224 78.6"),
    (dict(run("Quant-Noise", "PQ"), model="Quant-Noise"), "38 83.6"),
    (run("Q-BERT", "2/4-8-8"), "53 83.5"),
    (run("Q-BERT", "2/3-8-8"), "46 81.8"),
    (run("Q-BERT", "2-8-8"), "28 76.6"),
    (run("GOBO", "3-4-32"), "43 83.7"),
    (run("GOBO", "2-2-32"), "28 71.0"),
    (run("3-bit BERT (ours)", "3-3-8"), "41 84.2"),
    (run("3-bit TinyBERT (ours)", "3-3-8"), "25 83.7"),
    (run("TernaryBERT (ours)", "2-2-8"), "28 83.5"),
    (run("TernaryTinyBERT (ours)", "2-2-8"), "18 83.4"),
])
coverage("Main-body Tables 1–8. Format is transformer weights, embedding and activation precision. Paired metrics split in reported order. The STS-B pair stays positional because §4.1 names only one metric. Preserves Q-BERT sizes as printed in each table. Excludes figures and appendices.")
