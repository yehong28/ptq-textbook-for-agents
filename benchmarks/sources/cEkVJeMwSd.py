# TAH-Quant. Distributed setup from p. 7.
hardware="8 UCloud instances with one Nvidia RTX 3090 each, 8 pipeline stages"
table(8,"Table 1",[
    dict(method="FP32",format="FP32",activation_bits="32"),
    dict(method="AQ-SGD",activation_bits="4",mixed_precision="Forward 4, backward 8"),
    dict(method="TAH-Quant",activation_bits="~4",mixed_precision="Forward ~4, backward 6")
],[(dict(protocol="Network bandwidth "+bandwidth),v) for bandwidth,v in [
    ("1Gbps","2600 4749 5650"),("500Mbps","2482 4311 5749"),
    ("300Mbps","1761 4369 5120"),("100Mbps","751 3310 4045")
]],model="GPT2-xl",benchmark="Training",metric="Throughput",direction="higher",unit="tokens/s",hardware=hardware)
table(9,"Table 2",[dict(benchmark="MMLU"),dict(benchmark="ARC")],[
    (dict(group_size="8"),"64.60 50.34"),(dict(group_size="32"),"64.88 49.91"),(dict(group_size="128"),"64.34 49.66")
],model="Qwen2.5-3B",method="TAH-Quant",training="SFT",metric="Score",direction="higher",
  notes="Group size denotes the tile size in activation quantization.")
table(9,"Table 3",[
    dict(benchmark="ARC-Challenge",metric="Normalized accuracy"),
    dict(benchmark="TruthfulQA",metric="mc2"),dict(benchmark="WinoGrande",metric="Accuracy"),
    dict(benchmark="HumanEval",metric="pass@1"),dict(benchmark="AVG",metric="Average")
],[
    (dict(method="Origin-Qwen2.5"),"47.35 48.85 68.67 39.63 51.13"),
    (dict(method="SFT-FP16",format="FP16",training="SFT"),"50.00 50.49 69.38 66.46 59.08"),
    (dict(method="SFT-TAH-Quant",training="SFT"),"49.91 49.61 70.00 67.68 59.32")
],model="Qwen2.5-3B",direction="higher",evaluator="lm-evaluation-harness",shots="0",
    notes="Open-Platyups and Magicoder-110K appear as headers. The AVG column comes first in extracted row text. Zero-shot default per caption.")
coverage("Main Tables 1–3, pp. 8–9. Training curves and supplemental panels excluded.")
