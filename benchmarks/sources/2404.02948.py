# 2404.02948  PiSSA: Principal Singular Values and Singular

table(8, "Table 4", [
    {"split":"Q"},
    {"split":"K"},
    {"split":"V"},
    {"split":"O"},
    {"split":"Gate"},
    {"split":"Up"},
    {"split":"Down"},
    {"split":"AVG"},
], [
    ({"model":"LLaMA 2-7B","method":"QLoRA"}, "0 0 0 0 0 0 0 0"),
    ({"model":"LLaMA 2-7B","method":"loftQ","protocol":"Rank 128"}, "16.5 16.5 15.9 16.0 12.4 12.4 12.3 14.6"),
    ({"model":"LLaMA 2-7B","method":"PiSSA","protocol":"Rank 128"}, "27.9 27.2 18.7 18.6 15.8 13.6 13.6 19.4"),
    ({"model":"LLaMA 3-8B","method":"QLoRA"}, "0 0 0 0 0 0 0 0"),
    ({"model":"LLaMA 3-8B","method":"loftQ","protocol":"Rank 128"}, "16.4 29.8 28.8 16.1 11.9 11.7 11.7 18.1"),
    ({"model":"LLaMA 3-8B","method":"PiSSA","protocol":"Rank 128"}, "26.3 41.7 32.3 20.1 14.4 12.5 12.9 22.9"),
    ({"model":"LLaMA 3-70B","method":"QLoRA"}, "0 0 0 0 0 0 0 0"),
    ({"model":"LLaMA 3-70B","method":"LoftQ","protocol":"Rank 64"}, "6.1 17.8 17.0 6.0 4.3 4.4 4.2 8.5"),
    ({"model":"LLaMA 3-70B","method":"PiSSA","protocol":"Rank 64"}, "15.7 34.2 18.9 7.5 6.7 5.7 4.7 13.4"),
    ({"model":"LLaMA 3-70B","method":"PiSSA","protocol":"Rank 128"}, "23.2 49.0 30.5 12.5 10.1 8.8 8.2 20.3"),
],
    benchmark="Weight reconstruction",
    metric="Quantization error reduction ratio",
    direction="higher",
    unit="%",
    format="NF4",
    weight_bits="4")

coverage("Table 4 gives weight reconstruction error reduction by layer and rank. This is a parameter diagnostic, not task accuracy. GSM8K training curves and appendix comparisons are excluded.")
