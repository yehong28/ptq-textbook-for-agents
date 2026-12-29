# Q363  ProSST: Protein Language Modeling with Quantized Structure and Disentangled Attention

table(9, "Table 3", [
    {"benchmark":"DeepLoc","metric":"Accuracy","direction":"higher","unit":"%"},
    {"benchmark":"ProteinGYM","metric":"ρs","direction":"higher"},
    {"benchmark":"ProteinGYM","metric":"NDCG","direction":"higher"},
    {"benchmark":"ProteinGYM","metric":"Top-Recall","direction":"higher"},
    {"benchmark":"Pretraining","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"ProSST (K=4096)"}, "93.88(±0.15) 0.498 0.773 0.233 8.880"),
    ({"method":"ProSST (K=2048)"}, "94.32(±0.10) 0.504 0.777 0.239 9.033"),
    ({"method":"ProSST (K=1024)"}, "93.43(±0.15) 0.485 0.760 0.231 9.333"),
    ({"method":"ProSST (K=512)"}, "93.70(±0.16) 0.471 0.759 0.223 9.577"),
    ({"method":"ProSST (K=128)"}, "93.14(±0.04) 0.469 0.753 0.228 10.021"),
    ({"method":"ProSST (K=20)"}, "93.05(±0.13) 0.438 0.744 0.210 10.719"),
    ({"method":"ProSST (K=1)"}, "89.48(±0.24) 0.390 0.738 0.181 12.182"),
    ({"method":"ProSST (K=0)"}, "89.77(±0.26) 0.392 0.741 0.184 12.190"),
    ({"method":"ProSST (Foldseek)"}, "93.08(±0.22) 0.468 0.759 0.228 10.049"),
    ({"method":"ProSST (DSSP)"}, "93.16(±0.16) 0.439 0.760 0.204 10.009"),
],
    model="ProSST")

table(9, "Table 4", [
    {"benchmark":"DeepLoc","metric":"Accuracy","direction":"higher","unit":"%"},
    {"benchmark":"ProteinGYM","metric":"ρs","direction":"higher"},
    {"benchmark":"ProteinGYM","metric":"NDCG","direction":"higher"},
    {"benchmark":"ProteinGYM","metric":"Top-Recall","direction":"higher"},
    {"benchmark":"Pretraining","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"ProSST"}, "94.32(±0.10) 0.504 0.777 0.239 9.033"),
    ({"method":"ProSST (- P2R)"}, "91.31(±0.14) 0.478 0.778 0.227 9.173"),
    ({"method":"ProSST (- R2P)"}, "92.17(±0.32) 0.466 0.772 0.216 9.410"),
    ({"method":"ProSST (- R2S)"}, "90.48(±0.41) 0.438 0.766 0.208 12.142"),
    ({"method":"ProSST (- S2R)"}, "91.27(±0.20) 0.475 0.779 0.226 9.355"),
    ({"method":"ProSST (- PE)"}, "86.05(±0.65) 0.095 0.634 0.126 13.885"),
    ({"method":"ProSST (self-attention)"}, "90.37(±0.21) 0.401 0.728 0.189 12.346"),
],
    model="ProSST")

coverage("Tables 3 and 4 cover quantized structure and attention variants. K=0 omits structure tokens. The larger zero-shot and supervised comparisons are outstanding.")
