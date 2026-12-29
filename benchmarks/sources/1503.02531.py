# Foundational distillation study. These MNIST controls do not establish low-bit results.
problem=dict(benchmark="MNIST",split="test",notes="Distillation controls. This section does not specify a quantized representation or checkpoint release.")
table(4,"§3 Preliminary experiments",[dict(metric="classification errors",direction="lower",unit="examples")],[
    (dict(method="teacher",model="2 × 1200 ReLU",training="60,000 training cases, dropout, weight constraints, up to two pixels of jitter"),"67"),
    (dict(method="unregularized student",model="2 × 800 ReLU",training="No regularization"),"146"),
    (dict(method="distillation",model="2 × 800 ReLU",training="Additional soft targets at temperature 20"),"74")],**problem)
table(4,"§3 Transfer without threes",[dict(metric="classification errors"),dict(metric="errors on threes")],[
    (dict(method="distillation"),"206 133"),(dict(method="distillation + bias adjustment",protocol="Bias for 3 increased by 3.5 using test performance"),"109 14")],
    model="distilled network",direction="lower",unit="examples",training="Transfer set without digit 3",**problem)
table(4,"§3 Transfer without threes",[dict(metric="accuracy on threes")],[(dict(method="distillation + bias adjustment"),"98.6")],
    model="distilled network",direction="higher",unit="%",training="Transfer set without digit 3",protocol="Bias for 3 increased by 3.5 using test performance",**problem)
table(4,"§3 Transfer from sevens and eights",[dict(metric="classification error rate")],[
    (dict(method="distillation"),"47.3"),(dict(method="distillation + bias adjustment",protocol="Biases for 7 and 8 reduced by 7.6 using test performance"),"13.2")],
    model="distilled network",direction="lower",unit="%",training="Transfer set restricted to 7 and 8",**problem)
coverage("MNIST distillation passages on pp. 3–4. No weight precision assigned. Test-tuned biases explicitly flagged. Speech and proprietary JFT experiments excluded.")
