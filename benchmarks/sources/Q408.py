# Q408  VQ-Seg: Vector-Quantized Token Perturbation for Semi-Supervised Medical Image Segmentation

table(8, "Table 1", [
    {"training":"5% labeled","metric":"Dice","direction":"higher"},
    {"training":"5% labeled","metric":"Jaccard","direction":"higher"},
    {"training":"5% labeled","metric":"HD95","direction":"lower"},
    {"training":"5% labeled","metric":"ASD","direction":"lower"},
    {"training":"10% labeled","metric":"Dice","direction":"higher"},
    {"training":"10% labeled","metric":"Jaccard","direction":"higher"},
    {"training":"10% labeled","metric":"HD95","direction":"lower"},
    {"training":"10% labeled","metric":"ASD","direction":"lower"},
], [
    ({"method":"UNet-F","model":"UNet-F"}, "0.8345 0.7386 6.9634 2.2913 0.8345 0.7386 6.9634 2.2913"),
    ({"method":"UNet-S","model":"UNet-S"}, "0.4343 0.3118 26.0498 12.6188 0.6490 0.5175 21.4063 7.3382"),
    ({"method":"nnUNet-F","model":"nnUNet-F"}, "0.8259 0.7236 4.2533 1.4216 0.8259 0.7236 4.2533 1.4216"),
    ({"method":"nnUNet-S","model":"nnUNet-S"}, "0.4590 0.3438 13.2746 8.8636 0.6538 0.5194 25.2100 8.9332"),
    ({"method":"UA-MT","model":"UA-MT"}, "0.6029 0.4647 48.6681 24.6020 0.7222 0.5989 11.6724 5.4939"),
    ({"method":"MCNet","model":"MCNet"}, "0.6378 0.4970 15.2759 4.9231 0.7555 0.6414 16.1903 9.9647"),
    ({"method":"SSNet","model":"SSNet"}, "0.6328 0.4886 25.1005 9.3180 0.7480 0.6278 14.9581 7.3399"),
    ({"method":"BCP","model":"BCP"}, "0.6243 0.4854 26.9303 10.4789 0.7252 0.5994 18.9768 6.5105"),
    ({"method":"ARCO","model":"ARCO"}, "0.6162 0.4778 36.2256 14.6243 0.7246 0.5945 14.4803 4.3660"),
    ({"method":"ABD","model":"ABD"}, "0.6414 0.5024 12.5608 5.9661 0.7468 0.6244 12.6570 6.7437"),
    ({"method":"Unimatch","model":"Unimatch"}, "0.6493 0.5071 17.8700 5.4526 0.7511 0.6333 17.0178 5.7388"),
    ({"method":"Ours","model":"VQ-Seg"}, "0.6643 0.5257 12.2525 4.2276 0.7852 0.6731 11.6179 4.2094"),
],
    benchmark="LC",
    notes="The fully supervised references repeat across the two labeled-data panels.")

table(10, "Table 4", [
    {"training":"5% labeled"},
    {"training":"10% labeled"},
], [
    ({"model":"CLIP"}, "0.6421 0.7483"),
    ({"model":"BiomedCLIP"}, "0.6507 0.7629"),
    ({"model":"MAE"}, "0.6386 0.7541"),
    ({"model":"Rad-DINO"}, "0.6535 0.7793"),
    ({"model":"DINOv2"}, "0.6643 0.7852"),
],
    benchmark="LC",
    method="VQ-Seg",
    metric="Dice",
    direction="higher")

table(10, "Table 5", [
    {"training":"5% labeled"},
    {"training":"10% labeled"},
    {"metric":"Utilization","direction":None,"unit":"%"},
], [
    ({"format":"Codebook size 1024"}, "0.6531 0.7608 100"),
    ({"format":"Codebook size 2048"}, "0.6582 0.7748 100"),
    ({"format":"Codebook size 4096"}, "0.6627 0.7775 99"),
    ({"format":"Codebook size 16384"}, "0.6643 0.7852 98"),
    ({"format":"Codebook size 32768"}, "0.6595 0.7764 95"),
    ({"format":"Codebook size 65536"}, "0.6415 0.7638 92"),
],
    benchmark="LC",
    method="VQ-Seg",
    model="VQ-Seg",
    metric="Dice",
    direction="higher")

coverage("Tables 1, 4 and 5 include the LC comparison, foundation-model choices and the codebook sweep. Component and hyperparameter ablations and the wider ratio sweep remain outstanding.")
