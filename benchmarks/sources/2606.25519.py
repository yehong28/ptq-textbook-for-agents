# Quantization Inflates Reasoning: Token Inflation as a Hidden Cost of Low-Bit Reasoning Models
tasks = ["AIME25","GSM8K","GPQA-D","BBH","LiveCodeBench","MBPP"]
table(4,"Table 1",[dict(benchmark=b) for b in tasks+["Avg-R"]]+[dict(benchmark="Reasoning tasks",metric="Accuracy drop",direction="lower")]+
    [dict(benchmark=b) for b in ["HellaSwag","PIQA","MMLU-Pro","Avg-G"]]+[dict(benchmark="General tasks",metric="Accuracy drop",direction="lower")],[
    (dict(model="Qwen3-4B", method="BF16", format="BF16"), "76.7 94.0 70.0 87.0 15.0 92.0 72.5 — 50.0 81.0 60.0 63.7 —"),
    (dict(model="Qwen3-4B", method="RTN", format="INT4",weight_bits="4"), "50.0 91.0 58.0 84.0 19.0 65.0 61.2 11.3 51.0 83.0 62.0 65.3 −1.7"),
    (dict(model="Qwen3-4B", method="GPTQ", format="INT4",weight_bits="4"), "73.3 95.0 68.0 87.0 16.0 90.0 71.6 0.9 49.0 77.0 56.0 60.7 3.0"),
    (dict(model="Qwen3-4B", method="AWQ", format="INT4",weight_bits="4"), "80.0 95.0 63.0 89.0 18.0 94.0 73.2 −0.7 50.0 79.0 61.0 63.3 0.3"),
    (dict(model="Qwen3-4B", method="HQQ", format="INT4",weight_bits="4"), "70.0 95.0 64.0 89.0 17.0 89.0 70.7 1.8 50.0 79.0 58.0 62.3 1.3"),
    (dict(model="Qwen3-4B", method="ParoQuant", format="INT4",weight_bits="4"), "80.0 96.0 64.0 87.0 19.0 91.0 72.8 −0.4 50.0 81.0 61.0 64.0 −0.3"),
    (dict(model="Qwen3-4B", method="GPTQ", format="INT3",weight_bits="3"), "63.3 92.0 52.0 85.0 22.0 88.0 67.1 5.4 49.0 76.0 58.0 61.0 2.7"),
    (dict(model="Qwen3-4B", method="AWQ", format="INT3",weight_bits="3"), "20.0 89.0 44.0 78.0 2.0 41.0 45.7 26.8 48.0 76.0 57.0 60.3 3.3"),
    (dict(model="Qwen3-4B", method="HQQ", format="INT3",weight_bits="3"), "26.7 93.0 54.0 84.0 9.0 66.0 55.4 17.0 49.0 78.0 61.0 62.7 1.0"),
    (dict(model="Qwen3-4B", method="ParoQuant", format="INT3",weight_bits="3"), "43.3 96.0 50.0 84.0 34.0 91.0 66.4 6.1 50.0 77.0 57.0 61.3 2.3"),
    (dict(model="Phi4-plus-14B", method="BF16", format="BF16"), "73.3 44.0 55.0 17.0 0.0 39.0 38.1 — 64.0 82.0 77.0 74.3 —"),
    (dict(model="Phi4-plus-14B", method="RTN", format="INT4",weight_bits="4"), "60.0 26.0 61.0 16.0 0.0 38.0 33.5 4.6 62.0 81.0 76.0 73.0 1.3"),
    (dict(model="Phi4-plus-14B", method="GPTQ", format="INT4",weight_bits="4"), "53.3 41.0 64.0 18.0 0.0 41.0 36.2 1.9 62.0 81.0 78.0 73.7 0.6"),
    (dict(model="Phi4-plus-14B", method="AWQ", format="INT4",weight_bits="4"), "53.3 30.0 69.0 21.0 0.0 33.0 34.4 3.7 64.0 82.0 77.0 74.3 0.0"),
    (dict(model="Phi4-plus-14B", method="HQQ", format="INT4",weight_bits="4"), "60.0 48.0 66.0 15.0 0.0 43.0 38.7 −0.6 65.0 81.0 78.0 74.7 −0.3"),
    (dict(model="Phi4-plus-14B", method="GPTQ", format="INT3",weight_bits="3"), "50.0 32.0 51.0 15.0 0.0 22.0 28.3 9.7 60.0 82.0 75.0 72.3 2.0"),
    (dict(model="Phi4-plus-14B", method="AWQ", format="INT3",weight_bits="3"), "50.0 53.0 59.0 12.0 0.0 45.0 36.5 1.6 62.0 81.0 77.0 73.3 1.0"),
    (dict(model="Phi4-plus-14B", method="HQQ", format="INT3",weight_bits="3"), "33.3 37.0 49.0 12.0 1.0 36.0 28.1 10.0 61.0 82.0 74.0 72.3 2.0"),
    (dict(model="Qwen3-30B", method="BF16", format="BF16"), "86.7 97.0 71.0 84.0 21.0 89.0 74.8 — 59.0 80.0 80.0 73.0 —"),
    (dict(model="Qwen3-30B", method="RTN", format="INT4",weight_bits="4"), "83.3 95.0 70.0 90.0 22.0 93.0 75.6 −0.8 60.0 82.0 75.0 72.3 0.7"),
    (dict(model="Qwen3-30B", method="GPTQ", format="INT4",weight_bits="4"), "86.7 95.0 74.0 85.0 17.0 90.0 74.6 0.2 59.0 80.0 80.0 73.0 0.0"),
    (dict(model="Qwen3-30B", method="AWQ", format="INT4",weight_bits="4"), "83.3 96.0 72.0 90.0 18.0 85.0 74.1 0.7 59.0 78.0 78.0 71.7 1.3"),
    (dict(model="Qwen3-30B", method="HQQ", format="INT4",weight_bits="4"), "86.7 97.0 74.0 92.0 27.0 87.0 77.3 −2.5 60.0 79.0 81.0 73.3 −0.3"),
    (dict(model="Qwen3-30B", method="GPTQ", format="INT3",weight_bits="3"), "83.3 94.0 74.0 90.0 23.0 84.0 74.7 0.1 56.0 80.0 78.0 71.3 1.7"),
    (dict(model="Qwen3-30B", method="AWQ", format="INT3",weight_bits="3"), "73.3 96.0 64.0 88.0 15.0 74.0 68.4 6.4 56.0 78.0 72.0 68.7 4.3"),
    (dict(model="Qwen3-30B", method="HQQ", format="INT3",weight_bits="3"), "63.3 95.0 66.0 85.0 12.0 65.0 64.4 10.4 56.0 78.0 78.0 70.7 2.3"),
], metric="accuracy",direction="higher",notes="Authors attribute Phi4's zero LiveCodeBench scores to harness and format mismatches.")
table(5,"Table 2",[dict(benchmark=b,metric=m,unit=u) for b in tasks for m,u in [("Average CoT tokens","tokens"),("CTIR","%")]]+
    [dict(benchmark="Reasoning average",metric="CTIR",unit="%")],[
    (dict(model="Qwen3-4B", method="BF16", format="BF16"), "21307 — 1139 — 7796 — 2674 — 13459 — 4692 — —"),
    (dict(model="Qwen3-4B", method="RTN", format="INT4",weight_bits="4"), "24178 +13.5 1548 +35.9 10596 +35.9 5470 +104.6 17574 +30.6 6310 +34.5 +42.5"),
    (dict(model="Qwen3-4B", method="AWQ", format="INT4",weight_bits="4"), "22263 +4.5 1108 −2.7 7248 −7.0 2866 +7.2 14930 +10.9 6400 +36.4 +8.2"),
    (dict(model="Qwen3-4B", method="GPTQ", format="INT4",weight_bits="4"), "24388 +14.5 1157 +1.6 8565 +9.9 3417 +27.8 13930 +3.5 5380 +14.7 +12.0"),
    (dict(model="Qwen3-4B", method="HQQ", format="INT4",weight_bits="4"), "21795 +2.3 1202 +5.5 7626 −2.2 2995 +12.0 13303 −1.2 5597 +19.3 +6.0"),
    (dict(model="Qwen3-4B", method="ParoQuant", format="INT4",weight_bits="4"), "21652 +1.6 1136 −0.3 7744 −0.7 2905 +8.6 14416 +7.1 5240 +11.7 +4.7"),
    (dict(model="Qwen3-4B", method="AWQ", format="INT3",weight_bits="3"), "30924 +45.1 1529 +34.3 13876 +78.0 7599 +184.2 61590 +357.6 49609 +957.4 +276.1"),
    (dict(model="Qwen3-4B", method="GPTQ", format="INT3",weight_bits="3"), "25402 +19.2 1456 +27.8 8912 +14.3 3946 +47.6 23773 +76.6 9704 +106.8 +48.7"),
    (dict(model="Qwen3-4B", method="HQQ", format="INT3",weight_bits="3"), "26038 +22.2 2508 +120.2 16599 +112.9 7392 +176.4 49690 +269.2 54018 +1051.3 +292.1"),
    (dict(model="Qwen3-4B", method="ParoQuant", format="INT3",weight_bits="3"), "23814 +11.8 1241 +9.0 10148 +30.2 2883 +7.8 16124 +19.8 7918 +68.8 +24.5"),
    (dict(model="Qwen3-30B", method="BF16", format="BF16"), "18587 — 865 — 6071 — 1692 — 15374 — 3330 — —"),
    (dict(model="Qwen3-30B", method="RTN", format="INT4",weight_bits="4"), "23613 +27.0 1098 +27.0 7188 +18.4 2177 +28.7 28088 +82.7 5809 +74.4 +43.0"),
    (dict(model="Qwen3-30B", method="AWQ", format="INT4",weight_bits="4"), "20103 +8.2 996 +15.2 6743 +11.1 2096 +23.9 17063 +11.0 3902 +17.2 +14.4"),
    (dict(model="Qwen3-30B", method="GPTQ", format="INT4",weight_bits="4"), "18277 −1.7 912 +5.5 6671 +9.9 1853 +9.5 15355 −0.1 3302 −0.8 +3.7"),
    (dict(model="Qwen3-30B", method="HQQ", format="INT4",weight_bits="4"), "19844 +6.8 895 +3.6 6323 +4.1 1678 −0.8 15751 +2.5 3569 +7.2 +3.9"),
    (dict(model="Qwen3-30B", method="AWQ", format="INT3",weight_bits="3"), "21827 +17.4 982 +13.6 7352 +21.1 2194 +29.7 22131 +43.9 5700 +71.2 +32.8"),
    (dict(model="Qwen3-30B", method="GPTQ", format="INT3",weight_bits="3"), "18857 +1.5 964 +11.5 7233 +19.1 1932 +14.2 17583 +14.4 5114 +53.6 +19.0"),
    (dict(model="Qwen3-30B", method="HQQ", format="INT3",weight_bits="3"), "21183 +14.0 1036 +19.9 8380 +38.0 2388 +41.1 30812 +100.4 8235 +147.3 +60.1"),
])
quality = [dict(metric="accuracy",unit="%",direction="higher"),dict(metric="CoT tokens",unit="tokens")]
table(5,"Table 3",quality+[dict(metric="Tool calls")],[
    (dict(method="BF16",model="Qwen3-4B"), "52.12 6556 7.56"),
    (dict(method="GPTQ-INT4",model="Qwen3-4B"), "50.88 7425 7.85"),
    (dict(method="GPTQ-INT3",model="Qwen3-4B"), "31.38 7455 7.36"),
    (dict(method="BF16",model="Qwen3-30B"), "55.88 5351 7.44"),
    (dict(method="GPTQ-INT4",model="Qwen3-30B"), "54.12 5488 7.57"),
    (dict(method="GPTQ-INT3",model="Qwen3-30B"), "47.25 6611 7.46"),
],benchmark="BFCLv4-Multiturn")
table(8,"Table 4",quality,[
    (dict(prompt="–",weight_bits="4"), "90.0 5380"),
    (dict(prompt="do not think",weight_bits="4"), "90.0 4496"),
    (dict(prompt="few tokens",weight_bits="4"), "87.0 5211"),
    (dict(prompt="no restate",weight_bits="4"), "81.0 3767"),
    (dict(prompt="–",weight_bits="3"), "88.0 9704"),
    (dict(prompt="do not think",weight_bits="3"), "83.0 7494"),
    (dict(prompt="few tokens",weight_bits="3"), "77.0 6710"),
    (dict(prompt="no restate",weight_bits="3"), "80.0 7367"),
],model="Qwen3-4B",method="GPTQ",benchmark="MBPP")
coverage("Main Tables 1–4. Includes task-specific CoT lengths and reported inflation rates. Excludes plots.")
