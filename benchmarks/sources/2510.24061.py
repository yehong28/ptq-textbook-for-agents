# arXiv | 2510.24061

table(
    8, "Table 1",
    [
        {"method": "QLoRA"},
        {"method": "QA-LoRA"},
        {"method": "IR-QLoRA"},
        {"method": "FALQON"},
    ],
    [
        ({"model": "LLaMA-7B","training": "Alpaca","split": "Humanities"}, "0.3095 0.3413 0.3224 0.3322"),
        ({"model": "LLaMA-7B","training": "Alpaca","split": "STEM"}, "0.2902 0.3137 0.2997 0.3086"),
        ({"model": "LLaMA-7B","training": "Alpaca","split": "Social"}, "0.3507 0.3711 0.3659 0.3858"),
        ({"model": "LLaMA-7B","training": "Alpaca","split": "Other"}, "0.3685 0.4007 0.3762 0.3795"),
        ({"model": "LLaMA-7B","training": "Alpaca","split": "Average"}, "0.3272 0.3548 0.3388 0.3491"),
        ({"model": "LLaMA-13B","training": "Alpaca","split": "Humanities"}, "0.4253 0.4431 0.4157 0.4408"),
        ({"model": "LLaMA-13B","training": "Alpaca","split": "STEM"}, "0.3438 0.3834 0.3356 0.3638"),
        ({"model": "LLaMA-13B","training": "Alpaca","split": "Social"}, "0.5096 0.5398 0.4911 0.5414"),
        ({"model": "LLaMA-13B","training": "Alpaca","split": "Other"}, "0.5105 0.5426 0.5092 0.5259"),
        ({"model": "LLaMA-13B","training": "Alpaca","split": "Average"}, "0.4443 0.4729 0.4349 0.4644"),
        ({"model": "LLaMA-7B","training": "OASST1","split": "Humanities"}, "0.3367 0.3439 0.3362 0.3373"),
        ({"model": "LLaMA-7B","training": "OASST1","split": "STEM"}, "0.3143 0.3159 0.3232 0.3130"),
        ({"model": "LLaMA-7B","training": "OASST1","split": "Social"}, "0.3884 0.3890 0.3949 0.3776"),
        ({"model": "LLaMA-7B","training": "OASST1","split": "Other"}, "0.3972 0.4046 0.4010 0.3708"),
        ({"model": "LLaMA-7B","training": "OASST1","split": "Average"}, "0.3564 0.3609 0.3605 0.3481"),
        ({"model": "LLaMA-13B","training": "OASST1","split": "Humanities"}, "0.4355 0.4387 0.4321 0.4436"),
        ({"model": "LLaMA-13B","training": "OASST1","split": "STEM"}, "0.3717 0.3920 0.3765 0.3638"),
        ({"model": "LLaMA-13B","training": "OASST1","split": "Social"}, "0.5226 0.5499 0.5193 0.5349"),
        ({"model": "LLaMA-13B","training": "OASST1","split": "Other"}, "0.5272 0.5488 0.5375 0.5288"),
        ({"model": "LLaMA-13B","training": "OASST1","split": "Average"}, "0.4605 0.4769 0.4620 0.4645"),
    ],
    benchmark="MMLU",
    metric="Accuracy",
    direction="higher",
)

coverage("Extracted Table 1 (p. 8). Both fine-tuning datasets and sizes are retained. Tables 2 and 3 do not explicitly identify which of the two backbone sizes they use, so those results and timing data are excluded. Other tables, figures and appendix results remain outside this extraction.")
