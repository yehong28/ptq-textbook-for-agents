# ICLR | QlvNqskhdY

table(
    6, "Table 1",
    [
        {"metric": "Quantizer alone ΔNLL"},
        {"metric": "Δint"},
        {"metric": "Eviction alone ΔNLL"},
        {"metric": "Clean EM"},
    ],
    [
        ({"method": "GPTQ W4-g128","model": "Qwen2.5-7B","benchmark": "4k single needle","protocol": "SnapKV B=96","effective_bits": "4.16","notes": "95% paired bootstrap interval on interaction [+0.03, +1.14]"}, "-0.003 +0.57 +0.41 0.89"),
        ({"method": "AWQ W4-g128","model": "Qwen2.5-7B","benchmark": "4k single needle","protocol": "SnapKV B=96","effective_bits": "4.16","notes": "95% paired bootstrap interval on interaction [-0.58, +0.20]"}, "-0.004 -0.14 +0.41 0.89"),
        ({"method": "GPTQ W3-g128","model": "Qwen2.5-7B","benchmark": "4k single needle","protocol": "SnapKV B=96","effective_bits": "3.15","notes": "95% paired bootstrap interval on interaction [-0.59, +0.14]"}, "+0.014 -0.19 +0.41 0.89"),
        ({"method": "RTN W4-g128","model": "Qwen2.5-7B","benchmark": "4k single needle","protocol": "SnapKV B=96","effective_bits": "4.16","notes": "95% paired bootstrap interval on interaction [-0.61, +0.21]"}, "-0.003 -0.16 +0.41 0.89"),
        ({"method": "RTN W4-per-ch.","model": "Qwen2.5-7B","benchmark": "4k single needle","protocol": "SnapKV B=96","effective_bits": "4.00","notes": "95% paired bootstrap interval on interaction [+0.27, +1.66]"}, "+0.002 +0.93 +0.41 0.89"),
        ({"method": "RTN W3-g128","model": "Qwen2.5-7B","benchmark": "4k single needle","protocol": "SnapKV B=96","effective_bits": "3.15","notes": "95% paired bootstrap interval on interaction [+1.25, +2.76]"}, "+0.001 +2.00 +0.41 0.89"),
        ({"method": "GPTQ W4-g128","model": "Llama-3.1-8B","benchmark": "4k single needle","protocol": "SnapKV B=64","effective_bits": "4.16","notes": "95% paired bootstrap interval on interaction [-0.22, +0.44]"}, "-0.009 +0.09 +0.63 0.79"),
        ({"method": "RTN W4-per-ch.","model": "Llama-3.1-8B","benchmark": "4k single needle","protocol": "SnapKV B=64","effective_bits": "4.00","notes": "95% paired bootstrap interval on interaction [+2.28, +3.72]"}, "+0.146 +2.97 +0.63 0.79"),
        ({"method": "RTN W3-g128","model": "Llama-3.1-8B","benchmark": "4k single needle","protocol": "SnapKV B=64","effective_bits": "3.15","notes": "95% paired bootstrap interval on interaction [+1.28, +2.36]"}, "-0.010 +1.80 +0.63 0.79"),
        ({"method": "GPTQ W4-g128","model": "Qwen2.5-7B","benchmark": "16k single needle","protocol": "SnapKV B=96","effective_bits": "4.16","notes": "95% paired bootstrap interval on interaction [-0.05, +2.37]"}, "0.000 +1.11 +1.19 0.72"),
        ({"method": "GPTQ W3-g128","model": "Qwen2.5-7B","benchmark": "16k single needle","protocol": "SnapKV B=96","effective_bits": "3.15","notes": "95% paired bootstrap interval on interaction [+0.01, +3.55]"}, "0.000 +1.67 +1.19 0.72"),
        ({"method": "RTN W4-per-ch.","model": "Qwen2.5-7B","benchmark": "16k single needle","protocol": "SnapKV B=96","effective_bits": "4.00","notes": "95% paired bootstrap interval on interaction [+0.86, +3.86]"}, "+0.014 +2.29 +1.19 0.72"),
        ({"method": "RTN W3-g128","model": "Qwen2.5-7B","benchmark": "16k single needle","protocol": "SnapKV B=96","effective_bits": "3.15","notes": "95% paired bootstrap interval on interaction [+2.58, +6.14]"}, "+0.001 +4.30 +1.19 0.72"),
    ],

)

coverage("Extracted Table 1 (p. 6). The tail quantizer effect, interaction with its confidence interval, eviction-only effect and clean exact match are retained. Whole-answer and oracle diagnostics are omitted. Other tables, figures and appendix results remain outside this extraction.")
