# ICLR | W7Pi7omZu9

table(
    7, "Table 1",
    [
        {"model": "L2-7B"},
        {"model": "L2-13B"},
        {"model": "2-model Avg."},
    ],
    [
        ({"method": "RTN"}, "0.4467 0.4672 0.4570"),
        ({"method": "GPTQ"}, "0.4302 0.4320 0.4311"),
        ({"method": "AWQ"}, "0.4410 0.4516 0.4463"),
        ({"method": "AutoRound"}, "0.4484 0.4603 0.4544"),
        ({"method": "OmniQuant"}, "0.4474 0.4655 0.4565"),
        ({"method": "SliderQuant"}, "0.4750 0.5230 0.4990"),
        ({"method": "CPTQ-AVG"}, "0.4528 0.4833 0.4681"),
        ({"method": "ARCH-CPTQ"}, "0.4752 0.5227 0.4990"),
    ],
    weight_bits="2",
    activation_bits="16",
    protocol="K=8, mean of seeds 0, 1, 2",
    benchmark="Full checkpoint–task matrix",
    metric="AP",
    direction="higher",
)

table(
    7, "Table 1",
    [
        {"metric": "AP","direction": "higher"},
        {"metric": "AF","direction": "lower"},
        {"metric": "BWT","direction": "higher"},
        {"metric": "CA","direction": "higher"},
    ],
    [
        ({"method": "RTN"}, "0.4292 - - 0.4292"),
        ({"method": "GPTQ"}, "0.4524 0.0308 -0.0248 0.4737"),
        ({"method": "AutoRound"}, "0.4915 0.0193 -0.0124 0.5021"),
        ({"method": "SliderQuant"}, "0.5181 0.0399 -0.0001 0.5182"),
        ({"method": "CPTQ-AVG"}, "0.4954 0.0087 0.0039 0.4921"),
        ({"method": "ARCH-CPTQ"}, "0.5198 -0.0012 0.0256 0.4979"),
    ],
    weight_bits="2",
    activation_bits="16",
    protocol="K=8, mean of seeds 0, 1, 2",
    benchmark="Full checkpoint–task matrix",
    model="Five-model mean excluding DeepSeek-R1-Distill-Qwen-14B",
)

coverage("Extracted Table 1 (p. 7). Panel (a) and panel (b) have different aggregation scopes. Solver controls and storage comparisons are omitted. Other tables, figures and appendix results remain outside this extraction.")
