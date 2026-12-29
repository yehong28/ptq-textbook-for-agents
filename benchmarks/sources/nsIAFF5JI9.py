# One Token Owns the Calibration Hessian: Why Layer-wise Quantization Can Silently Break Instruction Following
llama = dict(model="Llama-3.1-8B-Instruct")
qwen = dict(model="Qwen2.5-14B-Instruct")
mistral = dict(model="Mistral-7B-Instruct-v0.3")
ifeval = dict(benchmark="IFEval", metric="mean strict and loose prompt and instruction accuracy", direction="higher", protocol="Greedy decoding on 541 prompts")
gptq = dict(method="GPTQ", weight_bits="3", group_size="128", calibration="128 separate C4 documents", format="Symmetric, act-order")
rtn = dict(method="RTN", weight_bits="3", group_size="128")
table(1, "Introduction, short-document comparison", [llama, qwen], [
    (dict(method="Unquantized"), "0.768 0.820"),
    (gptq, "0.155 0.426"),
    (rtn, "0.565 0.697"),
], **ifeval)
table(3, "Collapse that likelihood does not show", [
    dict(llama, benchmark="GSM8K"), dict(llama, benchmark="MMLU"), dict(qwen, benchmark="MMLU"),
    dict(qwen, benchmark="WikiText-2", metric="perplexity", direction="lower")
], [
    (gptq, "0.008 0.524 0.739 7.66"),
    (rtn, "0.280 0.416 0.698 9.26"),
], metric="score", direction="higher")
table(4, "Dependence on how the calibration text is cut", [llama, qwen, mistral], [
    (dict(gptq, calibration="128 C4 windows of 2048 tokens"), "0.645 0.766 0.187"),
], **ifeval)
table(4, "Mistral reference", [mistral], [(rtn, "0.420")], **ifeval)
table(8, "Section 6, Ablation", [llama, qwen, mistral], [
    (dict(method="Corrected objective, Eq. 8"), "0.638 0.736 0.433"),
    (dict(method="Output weighting only"), "0.329 0.580 0.475"),
], weight_bits="3", **ifeval)
table(8, "Section 6, Cost", [dict(benchmark="GSM8K"), dict(benchmark="MMLU")], [
    (dict(method="Corrected objective"), "0.548 0.514"),
], weight_bits="3", metric="score", direction="higher", **llama)
table(9, "Section 7, Across quantizers", [llama, qwen], [
    (dict(method="QuaRot"), "0.648 0.709"),
    (dict(method="AutoRound", calibration="Short documents"), "0.460 0.181"),
    (dict(method="AutoRound", calibration="Pile windows"), "0.716 0.793"),
], **ifeval)
coverage("Inline comparisons in the introduction, setup and Sections 6–7. No appendix tables transcribed. Other calibration controls and census summaries omitted.")
