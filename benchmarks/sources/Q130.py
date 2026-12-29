# QuEST: Stable Training of LLMs with 1-Bit Weights and Activations
table(6, "Table 1", [dict(weight_bits=b, activation_bits=b) for b in ("4", "3", "2", "1")], [
    (dict(model="Llama architecture 30M", method="STE"), "3.792 4.449 4.793 5.256"),
    (dict(model="Llama architecture 30M", method="QuaRot"), "3.338 3.612 4.481 4.932"),
    (dict(model="Llama architecture 30M", method="LSQ"), "3.315 3.410 3.598 3.991"),
    (dict(model="Llama architecture 30M", method="AdaBin"), "– – – 3.988"),
    (dict(model="Llama architecture 30M", method="QuEST"), "3.272 3.372 3.574 3.945"),
    (dict(model="Llama architecture 50M", method="STE"), "4.040 4.542 5.162 6.867"),
    (dict(model="Llama architecture 50M", method="QuaRot"), "3.201 3.695 4.566 5.007"),
    (dict(model="Llama architecture 50M", method="LSQ"), "3.240 3.290 3.501 3.862"),
    (dict(model="Llama architecture 50M", method="AdaBin"), "– – – 3.843"),
    (dict(model="Llama architecture 50M", method="QuEST"), "3.135 3.226 3.441 3.791"),
], benchmark="C4", metric="validation loss", split="validation", direction="lower", training="QAT pretraining on C4, Llama 2 tokenizer")
table(6, "Table 2", [dict(protocol="Training precision P = " + p) for p in ("1", "2", "3", "4", "8", "16")], [
    (dict(method="QuEST"), "0.02 0.16 0.43 0.70 1.02 1.00"),
    (dict(method="LSQ"), "0.02 0.12 0.32 0.56 0.87 1.00"),
], model="Llama architecture, scaling-law fit", benchmark="C4", metric="fitted parameter efficiency eff(P)", direction="higher",
   notes="Eq. 5 and §4.3 pool multiple model sizes. The 16-bit reference is fixed to 1.00.")
coverage("Main-body Tables 1 and 2, including the fitted scaling-law efficiencies separately from measured validation losses. Excludes figures and appendices.")
