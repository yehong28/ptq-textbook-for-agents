# ICLR | W7ENwItdpD

table(
    7, "Table 4",
    [
        {"benchmark": "114 NLL blocks","metric": "∆ NLL","direction": "lower"},
        {"benchmark": "ARC-Easy","metric": "∆ option-KL","direction": "lower"},
    ],
    [
        ({"method": "Additive, cap 2","notes": "Changes 2. Paired 95% intervals for ∆ NLL and ∆ ARC option-KL [−0.174, −0.060] and [−0.050, −0.025]"}, "−0.111 −0.038"),
        ({"method": "Additive, cap 4","notes": "Changes 4. Paired 95% intervals for ∆ NLL and ∆ ARC option-KL [−0.174, −0.060] and [−0.058, −0.029]"}, "−0.112 −0.044"),
        ({"method": "Additive, cap 8","notes": "Changes 8. Paired 95% intervals for ∆ NLL and ∆ ARC option-KL [−0.288, −0.065] and [−0.060, −0.026]"}, "−0.172 −0.043"),
        ({"method": "Endpoint beam","notes": "Changes 2. Paired 95% intervals for ∆ NLL and ∆ ARC option-KL [−0.260, −0.156] and [−0.040, −0.017]"}, "−0.206 −0.029"),
    ],
    model="Llama-3.2-1B",
    format="INT3",
    split="TEST",
    protocol="Differences from GPTQ without activation ordering",
)

coverage("Extracted Table 4 (p. 7). The table reports differences from the base, with paired intervals in notes. The earlier composition and predictiveness diagnostics are excluded. Other tables, figures and appendix results remain outside this extraction.")
