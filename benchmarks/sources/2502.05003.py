# QuEST small-model comparison
columns=[dict(weight_bits=b,activation_bits=b) for b in ["4","3","2","1"]]
for size,scores in [("30M",["3.792 4.449 4.793 5.256","3.338 3.612 4.481 4.932","3.315 3.410 3.598 3.991","– – – 3.988","3.272 3.372 3.574 3.945"]),
                    ("50M",["4.040 4.542 5.162 6.867","3.201 3.695 4.566 5.007","3.240 3.290 3.501 3.862","– – – 3.843","3.135 3.226 3.441 3.791"])]:
    table(6,"Table 1",columns,[(dict(method=m),v) for m,v in zip(["STE","QuaRot QAT extension","LSQ","AdaBin","QuEST"],scores)],
          benchmark="C4",split="validation",model=size,metric="loss",direction="lower",notes="AdaBin applies to W1A1 only.")
coverage("Table 1 includes every C4 comparison. Table 2 gives fitted scaling-law coefficients. Speedup plots and training curves remain untranscribed.")
