# JcQlSCOUlH  000

table(5, "Table 1", [
    {"benchmark":"Held-out teacher comparison","metric":"KL divergence","direction":"lower"},
    {"benchmark":"GSM8K","metric":"Accuracy","direction":"higher"},
    {"benchmark":"Six MC tasks","metric":"Average accuracy","direction":"higher"},
    {"benchmark":"MMLU","metric":"Accuracy","direction":"higher"},
], [
    ({"method":"teacher","protocol":"1×"}, "N/A 0.794 0.646 0.682"),
    ({"method":"final-loop reuse","protocol":"4×"}, "N/A 0.000 0.443 0.537"),
    ({"method":"LLA (loop)","protocol":"4×"}, "0.059 0.800 0.640 0.672"),
    ({"method":"mla head (head)","protocol":"4×"}, "0.122 0.522 0.585 0.657"),
    ({"method":"cla (layer)","protocol":"4×"}, "0.267 0.660 0.597 0.666"),
    ({"method":"kv quant (prec.)","protocol":"4×"}, "N/A 0.702 0.645 0.672"),
    ({"method":"LLA (loop)","protocol":"5.33×"}, "0.062 0.752 0.640 0.674"),
    ({"method":"mla head","protocol":"5.33×"}, "0.123 0.180 0.576 0.640"),
    ({"method":"LLA-2D","protocol":"5.33×"}, "0.078 0.760 0.628 0.674"),
    ({"method":"kv quant (prec.)","protocol":"5.33×"}, "N/A 0.122 0.621 0.607"),
    ({"method":"LLA (loop)","protocol":"21.33×"}, "0.128 0.740 0.622 0.668"),
    ({"method":"mla head","protocol":"21.33×"}, "0.128 0.680 0.613 0.633"),
    ({"method":"LLA-2D","protocol":"21.33×"}, "0.097 0.723 0.624 0.670"),
],
    model="Ouro-1.4B")

table(7, "Table 2", [
    {"benchmark":"Held-out teacher comparison","metric":"KL divergence","direction":"lower"},
    {"benchmark":"GSM8K","metric":"Oracle accuracy","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Served accuracy","direction":"higher"},
    {"benchmark":"Six MC tasks","metric":"Average accuracy","direction":"higher"},
    {"benchmark":"MMLU","metric":"Accuracy","direction":"higher","shots":"0"},
    {"benchmark":"Serving","metric":"Decode throughput at batch 32","direction":"higher","unit":"tokens/s"},
    {"benchmark":"Serving","metric":"Maximum batch size","direction":"higher"},
    {"benchmark":"Serving","metric":"Peak throughput","direction":"higher","unit":"tokens/s"},
    {"benchmark":"Serving","metric":"Cache per token","direction":"lower","unit":"KiB"},
], [
    ({"method":"teacher","protocol":"1.00×"}, "0.000 0.794 0.794 0.646 0.682 178 48 188 768.0"),
    ({"method":"LLA 4×","protocol":"4.00×"}, "0.059 0.788 0.308 0.640 0.672 210 192 481 192.0"),
    ({"method":"LLA 4× on-policy","protocol":"4.00×"}, "0.078 0.778 0.369 0.636 0.676 210 192 481 192.0"),
    ({"method":"LLA 14.2×","protocol":"14.22×"}, "0.104 0.744 0.005 0.628 0.662 223 768 933 54.0"),
    ({"method":"LLA 21.3×","protocol":"21.33×"}, "0.128 0.740 0.000 0.622 0.668 207 1024 1102 36.0"),
    ({"method":"LLA-D 512/64/512 oracle-trained","protocol":"15.06×"}, "0.191 0.665 0.000 0.582 0.649 214 768 3994 51.0"),
],
    model="Ouro-1.4B",
    hardware="1× B200",
    notes="4096 context. Oracle GSM8K covers the first 500 problems or 200 for LLA-D. Served decoding covers the full test set.")

table(9, "Table 4", [
    {"benchmark":"GSM8K","metric":"Streaming KL","direction":"lower"},
    {"benchmark":"GSM8K","metric":"Strict served accuracy","direction":"higher"},
    {"benchmark":"Six MC tasks","metric":"Average accuracy","direction":"higher"},
    {"benchmark":"Serving","metric":"Cache per token","direction":"lower","unit":"KiB"},
    {"benchmark":"Serving","metric":"Cache compression ratio","direction":"higher","unit":"×"},
], [
    ({"model":"Ouro-1.4B","method":"base codec","protocol":"LLA 4×"}, "0.084 0.308 0.640 192 4.0"),
    ({"model":"Ouro-1.4B","method":"+ exact window W =64","protocol":"LLA 4×"}, "0.067 0.509 0.640 204 3.8"),
    ({"model":"Ouro-1.4B","method":"+ served-objective fine-tune","protocol":"LLA 4×"}, "0.048 0.554 0.638 192 4.0"),
    ({"model":"Ouro-1.4B","method":"+ fine-tune + window W =64","protocol":"LLA 4×"}, "0.041 0.591 0.638 204 3.8"),
    ({"model":"Ouro-1.4B","method":"+ window-aware fine-tune, W =64","protocol":"LLA 4×"}, "0.032 0.674 0.639 204 3.8"),
    ({"model":"Ouro-1.4B","method":"base codec","protocol":"LLA 14.2×"}, "0.409 0.005 0.628 54 14.2"),
    ({"model":"Ouro-1.4B","method":"+ exact window W =128","protocol":"LLA 14.2×"}, "0.090 0.181 0.628 78 9.8"),
    ({"model":"Ouro-1.4B","method":"+ served-objective fine-tune","protocol":"LLA 14.2×"}, "0.254 0.005 0.623 54 14.2"),
    ({"model":"Ouro-1.4B","method":"+ fine-tune + window W =128","protocol":"LLA 14.2×"}, "0.065 0.200 0.623 78 9.8"),
    ({"model":"Ouro-1.4B","method":"+ window-aware fine-tune, W =128","protocol":"LLA 14.2×"}, "0.056 0.386 0.625 78 9.8"),
    ({"model":"Ouro-2.6B-Thinking","method":"base codec","protocol":"LLA 4×, 2-shot"}, "0.177 0.406 0.662 384 4.0"),
    ({"model":"Ouro-2.6B-Thinking","method":"+ exact window W =128","protocol":"LLA 4×, 2-shot"}, "0.084 0.658 0.662 432 3.6"),
    ({"model":"Ouro-2.6B-Thinking","method":"+ served-objective fine-tune","protocol":"LLA 4×, 2-shot"}, "0.067 0.732 0.666 384 4.0"),
    ({"model":"Ouro-2.6B-Thinking","method":"+ fine-tune + window W =128","protocol":"LLA 4×, 2-shot"}, "0.067 0.786 0.666 432 3.6"),
    ({"model":"Ouro-2.6B-Thinking","method":"+ window-aware fine-tune, W =128","protocol":"LLA 4×, 2-shot"}, "0.032 0.844 0.667 432 3.6"),
],
    notes="Streaming KL uses continuations for 64 GSM8K questions. Cache size is measured at 4k.")

coverage("Tables 1, 2 and 4 compare matched compression, oracle versus streaming decoding, serving capacity and window ablations. Table 3 diagnostics and flexible score parentheses are excluded.")
