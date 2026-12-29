# Explicit arXiv v1 fallback, separate from any OpenReview version.
rows=[(dict(method="Mapped TTFS-SNN",training="Without fine-tuning"),"93.51 93.21 83.35 77.27 21.8"),
      (dict(method="Mapped TTFS-SNN + fine-tuning",training="10 epochs"),"93.71±0.00 93.6±0.00 93.08±0.00 92.89±0.00 91.4±0.00")]
shared=dict(model="VGG16 TTFS-SNN",benchmark="CIFAR10",metric="accuracy",unit="%",direction="higher",
    notes="Figure labels from arXiv 2306.08744v1, a work-level match. Submission revision unverified.")
table(9,"Figure 5(c)",[dict(weight_bits=b) for b in ["12","10","8","6","4"]],rows,**shared)
table(9,"Figure 5(b)",[dict(protocol=n+" time steps per layer") for n in ["4096","1024","256","64","16"]],[
    (rows[0][0],"93.49 93.52 93.47 93.47 86.01"),(rows[1][0],"93.65±0.00 93.63±0.00 93.63±0.00 93.64±0.00 92.16±0.00")],**shared)
coverage("Figure 5(b,c) from the arXiv v1 preprint. Verified the PDF hash, curves and printed point labels on p. 9. The exact ICLR submission was unavailable. Other figures, controls and narrative claims pending.")
