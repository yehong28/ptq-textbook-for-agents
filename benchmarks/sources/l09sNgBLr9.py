# AVQ-Attention-2: Adaptive Vector-Quantized Attention with Exact Local Blocks and Linear-Cost Training
ade = dict(model="DPT-Large", benchmark="ADE20K", metric="mIoU", direction="higher")
imagenet = dict(model="ViT-B/8", benchmark="ImageNet-1k", metric="top-1 accuracy", direction="higher")
configs = [dict(c, protocol="M0/P/C=" + q) for c in (ade, imagenet) for q in ("32/8/4", "32/8/8")]
table(8, "Table 1", configs, [
    (dict(method="FlashAttention-2 baseline", training=None, notes="Baseline repeated in each comparison column"), "45.88 45.88 85.82 85.82"),
    (dict(method="FlashAttention-2, fine-tuned", training=None, notes="Baseline repeated in each comparison column"), "46.54 46.54 — —"),
    (dict(method="AVQ-attention, as published", training="Published setup, 4 ImageNet epochs"), "40.38 40.83 80.24 81.29"),
    (dict(method="AVQ, authors' setup"), "41.74 43.09 73.35 76.58"),
    (dict(method="AVQ + cluster means"), "43.36 44.47 80.74 82.43"),
    (dict(method="AVQ + exact local attention"), "45.49 45.35 84.56 84.77"),
    (dict(method="AVQ2"), "46.38 46.71 85.43 85.60"),
    (dict(method="AVQ", training="Drop-in, no training"), "13.98 18.22 5.59 12.55"),
    (dict(method="AVQ2", training="Drop-in, no training"), "43.79 44.17 84.05 84.75"),
], training="Fine-tuned 10 epochs on ADE20K or 1 epoch on ImageNet-1k")

def speed(c):
    return dict(c, metric="attention speedup over FlashAttention-2", unit="×")

table(9, "Table 2", [ade, speed(ade), imagenet, speed(imagenet)], [
    (dict(method="Swin", protocol="window 5"), "37.40 2.0 77.50 2.4"),
    (dict(method="Swin", protocol="window 7"), "40.76 2.9 80.98 2.3"),
    (dict(method="Swin", protocol="window 9"), "42.23 2.1 82.15 1.7"),
    (dict(method="Swin", protocol="window 11"), "43.69 2.5 83.12 2.1"),
    (dict(method="Swin", protocol="window 13"), "43.86 1.6 83.81 1.4"),
    (dict(method="NATTEN", protocol="kernel 5"), "39.31 2.2 79.71 1.7"),
    (dict(method="NATTEN", protocol="kernel 7"), "41.94 2.0 82.46 1.7"),
    (dict(method="NATTEN", protocol="kernel 9"), "43.49 1.9 83.82 1.5"),
    (dict(method="NATTEN", protocol="kernel 11"), "44.60 1.4 84.45 1.1"),
    (dict(method="Exact local only, Gilbert tiles", protocol="tile 32"), "38.50 3.5 77.96 2.9"),
    (dict(method="Exact local only, Gilbert tiles", protocol="tile 64"), "40.35 3.4 81.41 2.8"),
    (dict(method="Exact local only, Gilbert tiles", protocol="tile 128"), "43.64 2.9 83.34 2.3"),
    (dict(method="Exact local only, optimised tiles", protocol="tile 32"), "38.74 3.5 78.67 2.9"),
    (dict(method="Exact local only, optimised tiles", protocol="tile 64"), "41.97 3.4 81.89 2.8"),
    (dict(method="Exact local only, optimised tiles", protocol="tile 128"), "44.16 2.9 83.62 2.3"),
], training="Fine-tuned")

lengths = [dict(protocol="Sequence length " + s) for s in ["4608", "9216", "18432"]]
video = dict(model="V-JEPA 2 ViT-B/16", benchmark="Diving-48")
table(9, "Table 3", lengths, [
    (dict(method="Dense"), "77.72 85.99 90.20"),
    (dict(method="AVQ2, drop-in"), "76.09 82.59 86.90"),
    (dict(method="AVQ2 + distillation"), "79.70 83.20 89.29"),
    (dict(method="Dense encoder, AVQ2 probe"), "81.17 85.43 88.32"),
], metric="top-1 accuracy", direction="higher", training="Frozen encoder, attentive probe", **video)
table(9, "Table 3", lengths, [
    (dict(method="FlashAttention", metric="Encoder attention layer inference"), "1.068 3.967 15.895"),
    (dict(method="AVQ2", metric="Encoder attention layer inference"), "0.271 0.489 0.943"),
    (dict(method="FlashAttention", metric="Probe attention layer forward + backward"), "5.13 19.23 74.33"),
    (dict(method="AVQ2", metric="Probe attention layer forward + backward"), "4.26 6.19 11.05"),
], direction="lower", unit="ms", **video)
coverage("Main Tables 1–3. The repeated FlashAttention-2 references in Table 1 share the same setting. Figures and appendix excluded.")
