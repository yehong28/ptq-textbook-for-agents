# GN9otzf5o6  Published as a conference paper at ICLR 2026

table(6, "Table 1", [
    {"metric":"AP 50","direction":"higher"},
    {"metric":"AP 75","direction":"higher"},
    {"metric":"mAP s","direction":"higher"},
    {"metric":"mAP m","direction":"higher"},
    {"metric":"mAP l","direction":"higher"},
    {"metric":"mAP","direction":"higher"},
], [
    ({"method":"FP32"}, "58.4 41.9 22.6 43.5 50.8 39.0"),
    ({"method":"BRECQ","weight_bits":"8","activation_bits":"8"}, "58.2 41.7 22.4 43.3 50.8 38.9"),
    ({"method":"LiDAR-PTQ","weight_bits":"8","activation_bits":"8"}, "58.3 41.7 22.5 43.3 50.9 39.0"),
    ({"method":"Ours","weight_bits":"8","activation_bits":"8"}, "58.3 41.8 22.5 43.4 50.8 39.0"),
    ({"method":"BRECQ","weight_bits":"4","activation_bits":"8"}, "55.0 38.6 20.2 39.6 47.5 36.4"),
    ({"method":"LiDAR-PTQ","weight_bits":"4","activation_bits":"8"}, "54.8 38.7 20.3 39.5 47.3 36.3"),
    ({"method":"Ours","weight_bits":"4","activation_bits":"8"}, "55.0 38.8 20.2 39.5 47.5 36.4"),
    ({"method":"BRECQ","weight_bits":"4","activation_bits":"4"}, "52.1 36.1 18.5 36.7 44.9 34.0"),
    ({"method":"LiDAR-PTQ","weight_bits":"4","activation_bits":"4"}, "52.6 36.5 18.9 37.8 44.8 34.4"),
    ({"method":"Ours","weight_bits":"4","activation_bits":"4"}, "52.6 36.7 18.6 37.5 46.1 34.7"),
],
    model="RetinaNet RegNet-3.2GF",
    benchmark="COCO")

table(6, "Table 1", [
    {"metric":"AP 50","direction":"higher"},
    {"metric":"AP 75","direction":"higher"},
    {"metric":"mAP s","direction":"higher"},
    {"metric":"mAP m","direction":"higher"},
    {"metric":"mAP l","direction":"higher"},
    {"metric":"mAP","direction":"higher"},
], [
    ({"method":"FP32"}, "58.1 41.2 21.6 41.6 49.1 37.9"),
    ({"method":"BRECQ","weight_bits":"8","activation_bits":"8"}, "58.0 41.1 21.4 41.5 49.3 37.8"),
    ({"method":"LiDAR-PTQ","weight_bits":"8","activation_bits":"8"}, "57.9 41.2 21.2 41.6 49.2 37.7"),
    ({"method":"Ours","weight_bits":"8","activation_bits":"8"}, "58.1 41.1 21.5 41.6 48.9 37.8"),
    ({"method":"BRECQ","weight_bits":"4","activation_bits":"8"}, "55.8 38.9 19.6 39.6 47.2 36.0"),
    ({"method":"LiDAR-PTQ","weight_bits":"4","activation_bits":"8"}, "55.7 38.9 19.6 39.5 47.2 36.0"),
    ({"method":"Ours","weight_bits":"4","activation_bits":"8"}, "55.9 39.2 19.8 39.6 47.4 36.1"),
    ({"method":"BRECQ","weight_bits":"4","activation_bits":"4"}, "52.1 35.1 18.0 36.6 42.6 32.7"),
    ({"method":"LiDAR-PTQ","weight_bits":"4","activation_bits":"4"}, "54.0 36.7 19.0 37.6 44.6 34.3"),
    ({"method":"Ours","weight_bits":"4","activation_bits":"4"}, "54.7 37.3 19.2 38.3 45.2 34.7"),
],
    model="Faster R-CNN ResNet-50",
    benchmark="COCO")

table(6, "Table 1", [
    {"metric":"mATE","direction":"lower"},
    {"metric":"mASE","direction":"lower"},
    {"metric":"mAOE","direction":"lower"},
    {"metric":"mAVE","direction":"lower"},
    {"metric":"mAAE","direction":"lower"},
    {"metric":"mAP","direction":"higher"},
    {"metric":"NDS","direction":"higher"},
], [
    ({"method":"FP32"}, "0.778 0.274 0.442 0.851 0.202 33.8 41.4"),
    ({"method":"BRECQ","weight_bits":"8","activation_bits":"8"}, "0.778 0.274 0.438 0.852 0.203 33.5 41.2"),
    ({"method":"LiDAR-PTQ","weight_bits":"8","activation_bits":"8"}, "0.777 0.276 0.441 0.848 0.203 33.5 41.3"),
    ({"method":"Ours","weight_bits":"8","activation_bits":"8"}, "0.777 0.274 0.444 0.852 0.201 33.6 41.3"),
    ({"method":"BRECQ","weight_bits":"4","activation_bits":"8"}, "0.814 0.282 0.499 0.949 0.218 29.0 36.9"),
    ({"method":"LiDAR-PTQ","weight_bits":"4","activation_bits":"8"}, "0.813 0.284 0.494 0.956 0.222 28.8 36.8"),
    ({"method":"Ours","weight_bits":"4","activation_bits":"8"}, "0.812 0.280 0.488 0.945 0.217 29.1 37.1"),
    ({"method":"BRECQ","weight_bits":"4","activation_bits":"4"}, "0.866 0.285 0.523 0.962 0.232 24.8 33.8"),
    ({"method":"LiDAR-PTQ","weight_bits":"4","activation_bits":"4"}, "0.850 0.287 0.539 0.967 0.232 25.2 34.0"),
    ({"method":"Ours","weight_bits":"4","activation_bits":"4"}, "0.840 0.283 0.495 0.946 0.230 26.4 35.2"),
],
    model="DETR3D ResNet-101",
    benchmark="nuScenes")

table(6, "Table 1", [
    {"metric":"mATE","direction":"lower"},
    {"metric":"mASE","direction":"lower"},
    {"metric":"mAOE","direction":"lower"},
    {"metric":"mAVE","direction":"lower"},
    {"metric":"mAAE","direction":"lower"},
    {"metric":"mAP","direction":"higher"},
    {"metric":"NDS","direction":"higher"},
], [
    ({"method":"FP32"}, "0.288 0.254 0.326 0.282 0.187 56.3 64.8"),
    ({"method":"BRECQ","weight_bits":"8","activation_bits":"8"}, "0.298 0.257 0.348 0.294 0.182 54.4 63.4"),
    ({"method":"LiDAR-PTQ","weight_bits":"8","activation_bits":"8"}, "0.299 0.258 0.353 0.290 0.183 54.4 63.4"),
    ({"method":"Ours","weight_bits":"8","activation_bits":"8"}, "0.297 0.257 0.346 0.293 0.182 54.7 63.6"),
    ({"method":"BRECQ","weight_bits":"4","activation_bits":"8"}, "0.309 0.261 0.378 0.309 0.193 51.7 61.4"),
    ({"method":"LiDAR-PTQ","weight_bits":"4","activation_bits":"8"}, "0.309 0.260 0.390 0.309 0.187 50.7 60.8"),
    ({"method":"Ours","weight_bits":"4","activation_bits":"8"}, "0.304 0.259 0.376 0.304 0.192 52.2 61.7"),
    ({"method":"BRECQ","weight_bits":"4","activation_bits":"4"}, "0.324 0.263 0.406 0.356 0.193 43.4 56.3"),
    ({"method":"LiDAR-PTQ","weight_bits":"4","activation_bits":"4"}, "0.326 0.272 0.431 0.366 0.192 39.5 54.0"),
    ({"method":"Ours","weight_bits":"4","activation_bits":"4"}, "0.319 0.261 0.401 0.343 0.189 46.6 58.1"),
],
    model="CenterPoint VoxelNet",
    benchmark="nuScenes")

coverage("Table 1 includes both detection settings, the two backbones per setting, the reference and every W/A group. Clustering and component ablations are omitted.")
