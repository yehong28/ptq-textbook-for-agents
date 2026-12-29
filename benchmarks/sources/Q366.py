# Q366  QUEEN: QUantized Efficient ENcoding of Dynamic Gaussians for Streaming Free-viewpoint Videos

table(8, "Table 1", [
    {"metric":"PSNR","direction":"higher","unit":"dB"},
    {"metric":"SSIM","direction":"higher"},
    {"metric":"LPIPS","direction":"lower"},
    {"metric":"Storage","direction":"lower","unit":"MB"},
    {"metric":"Training","direction":"lower","unit":"s"},
    {"metric":"Rendering","direction":"higher","unit":"FPS"},
], [
    ({"model":"NeRFPlayer","method":"NeRFPlayer","protocol":"Offline"}, "30.69 0.932 0.209 17.10 72 0.05"),
    ({"model":"HyperReel","method":"HyperReel","protocol":"Offline"}, "31.10 0.928 - 1.20 104 2.00"),
    ({"model":"SpaceTime","method":"SpaceTime","protocol":"Offline"}, "32.05 0.948 - 0.67 20 140"),
    ({"model":"StreamRF","method":"StreamRF","protocol":"Online"}, "30.68 - - 31.4 15 8.3"),
    ({"model":"TeTriRF","method":"TeTriRF","protocol":"Online"}, "30.43 0.906 0.248 0.06 39 4"),
    ({"model":"3DGStream","method":"3DGStream","protocol":"Online"}, "31.67 - - 7.83 12 215"),
    ({"model":"3DGStream*","method":"3DGStream*","protocol":"Online"}, "31.58 0.941 0.140 7.80 8.5 261"),
    ({"model":"QUEEN-s (ours)","method":"QUEEN-s (ours)","protocol":"Online"}, "31.89 0.945 0.139 0.68 4.65 345"),
    ({"model":"QUEEN-m (ours)","method":"QUEEN-m (ours)","protocol":"Online"}, "32.03 0.946 0.137 0.69 5.96 321"),
    ({"model":"QUEEN-l (ours)","method":"QUEEN-l (ours)","protocol":"Online"}, "32.19 0.946 0.136 0.75 7.9 248"),
],
    benchmark="Neural 3D Video (N3DV)",
    notes="3DGStream* is the authors’ reimplementation on the NVIDIA A100 used by QUEEN.")

table(8, "Table 1", [
    {"metric":"PSNR","direction":"higher","unit":"dB"},
    {"metric":"SSIM","direction":"higher"},
    {"metric":"LPIPS","direction":"lower"},
    {"metric":"Storage","direction":"lower","unit":"MB"},
    {"metric":"Training","direction":"lower","unit":"s"},
    {"metric":"Rendering","direction":"higher","unit":"FPS"},
], [
    ({"model":"NeRFPlayer","method":"NeRFPlayer","protocol":"Offline"}, "25.8 0.848 0.329 17.1 ∼72 0.12"),
    ({"model":"HyperReel","method":"HyperReel","protocol":"Offline"}, "28.8 0.874 - 1.2 ∼108 4"),
    ({"model":"SpaceTime","method":"SpaceTime","protocol":"Offline"}, "29.2 0.916 - 1.2 ∼72 99"),
    ({"model":"3DGStream*","method":"3DGStream*","protocol":"Online"}, "25.18 0.876 0.255 8.83 32.4 221"),
    ({"model":"QUEEN-l (ours)","method":"QUEEN-l (ours)","protocol":"Online"}, "29.22 0.915 0.208 1.79 19.7 183"),
],
    benchmark="Immersive",
    notes="3DGStream* is the authors’ reimplementation on the NVIDIA A100 used by QUEEN.")

coverage("Table 1 includes the reported quality, storage and speed metrics for both datasets. The ablation tables remain untranscribed.")
