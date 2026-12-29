# Q445 | FALQON: Accelerating LoRA Fine-tuning with Low-Bit Floating-Point Arithmetic

table(
    8, "Table 1",
    [
        {"benchmark": "Training","metric": "Time per step","unit": "s","direction": "lower"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","split": "Humanities"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","split": "STEM"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","split": "Social"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","split": "Other"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","split": "Average"},
    ],
    [
        ({"method": "QLoRA","model": "LLaMA-7B","training": "Alpaca"}, "5.45 0.3095 0.2902 0.3507 0.3685 0.3272"),
        ({"method": "QA-LoRA","model": "LLaMA-7B","training": "Alpaca"}, "9.44 0.3413 0.3137 0.3711 0.4007 0.3548"),
        ({"method": "IR-QLoRA","model": "LLaMA-7B","training": "Alpaca"}, "8.27 0.3224 0.2997 0.3659 0.3762 0.3388"),
        ({"method": "FALQON","model": "LLaMA-7B","training": "Alpaca"}, "1.80 0.3322 0.3086 0.3858 0.3795 0.3491"),
        ({"method": "QLoRA","model": "LLaMA-13B","training": "Alpaca"}, "9.37 0.4253 0.3438 0.5096 0.5105 0.4443"),
        ({"method": "QA-LoRA","model": "LLaMA-13B","training": "Alpaca"}, "18.02 0.4431 0.3834 0.5398 0.5426 0.4729"),
        ({"method": "IR-QLoRA","model": "LLaMA-13B","training": "Alpaca"}, "14.46 0.4157 0.3356 0.4911 0.5092 0.4349"),
        ({"method": "FALQON","model": "LLaMA-13B","training": "Alpaca"}, "3.26 0.4408 0.3638 0.5414 0.5259 0.4644"),
        ({"method": "QLoRA","model": "LLaMA-7B","training": "OASST1"}, "5.45 0.3367 0.3143 0.3884 0.3972 0.3564"),
        ({"method": "QA-LoRA","model": "LLaMA-7B","training": "OASST1"}, "9.38 0.3439 0.3159 0.3890 0.4046 0.3609"),
        ({"method": "IR-QLoRA","model": "LLaMA-7B","training": "OASST1"}, "8.34 0.3362 0.3232 0.3949 0.4010 0.3605"),
        ({"method": "FALQON","model": "LLaMA-7B","training": "OASST1"}, "1.79 0.3373 0.3130 0.3776 0.3708 0.3481"),
        ({"method": "QLoRA","model": "LLaMA-13B","training": "OASST1"}, "9.35 0.4355 0.3717 0.5226 0.5272 0.4605"),
        ({"method": "QA-LoRA","model": "LLaMA-13B","training": "OASST1"}, "18.25 0.4387 0.3920 0.5499 0.5488 0.4769"),
        ({"method": "IR-QLoRA","model": "LLaMA-13B","training": "OASST1"}, "15.22 0.4321 0.3765 0.5193 0.5375 0.4620"),
        ({"method": "FALQON","model": "LLaMA-13B","training": "OASST1"}, "3.24 0.4436 0.3638 0.5349 0.5288 0.4645"),
    ],

)

coverage("Extracted Table 1 (p. 8). Only Table 1 panels with explicit model sizes. Trainable parameter counts and speedup annotations are omitted. Other tables, figures and appendix results remain outside this extraction.")
