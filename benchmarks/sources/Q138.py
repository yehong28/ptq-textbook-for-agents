# Scaling Laws for Floating–Point Quantization Training
table(4,"Section 3.4, Figure 2b discussion",[{}],[
    (dict(method="P5 quantization",format="FP3"),"2"),
],model="LLaMA architecture",benchmark="Dolma V1.7 subset",metric="Maximum reported loss increase",unit="%",direction="lower",
    notes="P5 is dY2 in Figure 2. The discussion gives an upper value and does not specify a checkpoint for it.")
coverage("Explicit relative loss increase in Section 3.4. Main-body scaling curves and fitted predictions excluded. Detailed tables follow the references.")
