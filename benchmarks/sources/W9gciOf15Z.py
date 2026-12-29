# ICLR | W9gciOf15Z

table(
    9, "Table 2",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "H 128"}, "6.98561"),
        ({"method": "H 256"}, "6.78784"),
        ({"method": "H 512"}, "6.71592"),
        ({"method": "H 1024"}, "6.61284"),
        ({"method": "Full"}, "6.54047"),
    ],
    model="Mistral-7B",
    weight_bits="3",
    activation_bits="4",
    protocol="Rotation domain, FP64 hooks",
)

coverage("Extracted Table 2 (p. 9). The rotation-domain comparison retains absolute perplexity. Relative improvements and projector latency are omitted. Other tables, figures and appendix results remain outside this extraction.")
