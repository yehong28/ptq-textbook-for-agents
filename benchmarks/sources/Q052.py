# Quantized Distributed Training of Large Models with Convergence Guarantees
ppl = dict(benchmark="C4", metric="perplexity", direction="lower", training="Distributed pretraining")
table(8, "Table 1", [dict(model="GPT-"+s) for s in ["125M","350M","1.3B"]], [
    (dict(method="Baseline", weight_bits="32", protocol="FP16 gradients"), "35.81 23.94 18.00"),
    (dict(method="QSDP", weight_bits="8", protocol="8-bit gradients", format="Uniform"), "35.58 23.95 18.34"),
], **ppl)
table(8, "Table 2", [dict(protocol=b+"-bit gradients") for b in ["6","5","4"]], [
    (dict(weight_bits="6"), "35.74 36.08 35.84"),
    (dict(weight_bits="5"), "36.01 35.94 36.36"),
    (dict(weight_bits="4"), "37.11 37.38 37.61"),
], method="QSDP", format="Uniform", model="GPT-2 125M", **ppl)
table(9, "Table 3", [dict(model="GPT-2 125M")], [(dict(method="Baseline"), "35.81")], **ppl)
table(9, "Table 3", [dict(weight_bits=w,protocol=g+"-bit gradients")
                      for w,g in [("6","4"),("5","4"),("4","4"),("4","32")]], [
    (dict(method="Uniform"), "35.81 36.34 37.61 37.11"),
    (dict(method="Learned"), "35.75 36.01 36.94 36.55"),
], model="GPT-2 125M", **ppl)
coverage("Main-body Tables 1–3. Table 2 rows are weight widths and columns gradient widths. Table 3 has a shared baseline and prints separate values for uniform and learned levels. Training communication results only. Figures and appendices excluded.")
