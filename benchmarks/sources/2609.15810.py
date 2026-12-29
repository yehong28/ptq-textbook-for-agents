# 2609.15810  VC-ATTENTION: VALUE SMOOTHING AND SOFTMAX CASTING FOR LOW-BIT ATTENTION

table(7, "Table 2", [
    {"model":"MiniMax-H3 distilled","metric":"Attention speedup","direction":"higher","unit":"×"},
    {"model":"Wan2.2-T2V-A14B","metric":"PSNR","direction":"higher"},
    {"model":"Wan2.2-T2V-A14B","metric":"SSIM","direction":"higher"},
    {"model":"Wan2.2-T2V-A14B","metric":"LPIPS","direction":"lower"},
    {"model":"LongCat-Video","metric":"PSNR","direction":"higher"},
    {"model":"LongCat-Video","metric":"SSIM","direction":"higher"},
    {"model":"LongCat-Video","metric":"LPIPS","direction":"lower"},
    {"model":"HunyuanVideo-1.5","metric":"PSNR","direction":"higher"},
    {"model":"HunyuanVideo-1.5","metric":"SSIM","direction":"higher"},
    {"model":"HunyuanVideo-1.5","metric":"LPIPS","direction":"lower"},
    {"model":"MiniMax-H3 distilled","metric":"PSNR","direction":"higher"},
    {"model":"MiniMax-H3 distilled","metric":"SSIM","direction":"higher"},
    {"model":"MiniMax-H3 distilled","metric":"LPIPS","direction":"lower"},
], [
    ({"method":"FlashAttention-4","format":"BF16"}, "1.00 – – – – – – – – – – – –"),
    ({"method":"SageAttention2","format":"QK/PV 8/8","hardware":"B200"}, "– 20.3 0.730 0.206 23.1 0.793 0.122 15.6 0.581 0.382 19.9 0.723 0.252"),
    ({"method":"FlashAttention-4 (8-bit)","format":"QK/PV 8/8","hardware":"B200"}, "1.24 18.8 0.686 0.248 21.3 0.753 0.154 15.9 0.592 0.370 20.2 0.731 0.243"),
    ({"method":"FlashAttention-4 (8-bit) + QK Hadamard","format":"QK/PV 8/8","hardware":"B200"}, "1.24 18.8 0.685 0.253 21.6 0.762 0.148 16.0 0.593 0.367 20.5 0.737 0.233"),
    ({"method":"Attn-QAT†","format":"QK/PV 4/8","hardware":"B200"}, "1.40 15.5 0.561 0.428 16.4 0.556 0.398 12.2 0.459 0.562 15.0 0.581 0.467"),
    ({"method":"Ours (V-Smooth)","format":"QK/PV 8/8","hardware":"B200"}, "1.21 22.6 0.792 0.152 24.5 0.822 0.102 18.4 0.675 0.271 21.0 0.751 0.218"),
    ({"method":"Ours (V-Smooth + ExpCast)⋆","format":"QK/PV 8/8","hardware":"B200"}, "1.59 20.5 0.744 0.191 23.8 0.807 0.109 17.5 0.648 0.301 20.2 0.726 0.248"),
    ({"method":"SageAttention3","format":"QK/PV 4/4","hardware":"RTX PRO 6000"}, "2.30 13.7 0.501 0.472 15.1 0.526 0.382 10.6 0.417 0.636 16.1 0.587 0.408"),
    ({"method":"SageAttention3 + QK Hadamard","format":"QK/PV 4/4","hardware":"RTX PRO 6000"}, "2.30 14.0 0.512 0.451 15.1 0.530 0.375 10.6 0.417 0.631 16.0 0.588 0.403"),
    ({"method":"Ours (V-Smooth)","format":"QK/PV 4/4","hardware":"RTX PRO 6000"}, "2.85 16.8 0.614 0.320 19.6 0.692 0.202 14.6 0.560 0.437 16.8 0.607 0.377"),
    ({"method":"Ours (V-Smooth + ExpCast)⋆","format":"QK/PV 4/4","hardware":"RTX PRO 6000"}, "3.67 16.3 0.600 0.340 19.1 0.674 0.218 14.4 0.554 0.446 16.8 0.607 0.378"),
    ({"method":"Attn-QAT†","format":"QK/PV 4/4","hardware":"B300"}, "1.36 13.8 0.502 0.502 14.9 0.533 0.394 9.6 0.370 0.669 14.5 0.573 0.478"),
    ({"method":"Attn-QAT† + QK Hadamard","format":"QK/PV 4/4","hardware":"B300"}, "1.36 13.6 0.500 0.493 15.4 0.551 0.366 9.7 0.370 0.661 15.0 0.587 0.456"),
    ({"method":"Direct-P (accurate)","format":"QK/PV 4/4","hardware":"B300"}, "1.56 NaN NaN NaN 13.5 0.485 0.456 9.8 0.376 0.661 NaN NaN NaN"),
    ({"method":"Direct-P (fast)","format":"QK/PV 4/4","hardware":"B300"}, "1.81 NaN NaN NaN NaN NaN NaN NaN NaN NaN NaN NaN NaN"),
    ({"method":"Ours (V-Smooth)","format":"QK/PV 4/4","hardware":"B300"}, "1.32 17.3 0.635 0.302 19.9 0.705 0.192 13.8 0.516 0.468 16.7 0.636 0.373"),
    ({"method":"Ours (V-Smooth + ExpCast)⋆","format":"QK/PV 4/4","hardware":"B300"}, "2.07 16.5 0.609 0.334 19.5 0.689 0.206 13.1 0.493 0.497 16.3 0.624 0.390"),
],
    benchmark="Matched-seed BF16 FlashAttention-4 reference",
    notes="† denotes the training-free variant and ⋆ the deployed kernel. NaN indicates non-finite output and an aborted run.")

table(8, "Table 3", [
    {"metric":"PSNR","direction":"higher"},
    {"metric":"SSIM","direction":"higher"},
    {"metric":"LPIPS","direction":"lower"},
    {"metric":"Attention speedup","direction":"higher","unit":"×"},
], [
    ({"method":"SageAttention3"}, "15.78 0.563 0.367 2.28"),
    ({"method":"Ours"}, "18.60 0.651 0.262 2.87"),
    ({"method":"Ours + V-Smooth"}, "20.45 0.715 0.198 2.84"),
    ({"method":"Ours + ExpCast"}, "17.88 0.627 0.283 3.71"),
    ({"method":"Ours + V-Smooth + ExpCast"}, "19.93 0.696 0.214 3.68"),
],
    benchmark="BF16 FlashAttention-4 reference",
    model="LongCat-Video",
    hardware="RTX PRO 6000",
    protocol="32 of 100 prompts. V-Smooth uses the first 25% of steps.")

coverage("Tables 2 and 3 include fidelity, relative attention speed and component ablations. Grouping experiments, speed plots and appendix VBench results are excluded.")
