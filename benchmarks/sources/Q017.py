# Feature Quantization Improves GAN Training
cols=[dict(metric=k,direction=d) for k,d in [("FID*","lower"),("IS*","higher"),("FID","lower"),("IS","higher")]]
table(6,"Table 1",cols,[
    (dict(model="SN-GAN",method="SN-GAN"), "14.26 8.22 - -"),
    (dict(model="R-MMD-GAN",method="R-MMD-GAN"), "16.21 8.29 - -"),
    (dict(model="BigGAN",method="BigGAN"), "6.04 8.43 6.30±.20 8.31±.12"),
    (dict(model="FQ-BigGAN",method="FQ-BigGAN"), "5.34 8.50 5.59±.12 8.48±.03"),
],benchmark="CIFAR-10",notes="Asterisks denote best scores. Other columns are averages with standard deviations.")
table(7,"Table 2",cols,[
    (dict(model="SN-GAN",method="SN-GAN"), "16.77 7.01 - -"),
    (dict(model="TAC-GAN",method="TAC-GAN"), "7.22 9.34 - -"),
    (dict(model="FQ-TAC-GAN",method="FQ-TAC-GAN"), "7.15 9.74 7.21±.10 9.69±.04"),
    (dict(model="BigGAN",method="BigGAN"), "8.64 9.46 9.01±.44 9.36±.10"),
    (dict(model="FQ-BigGAN",method="FQ-BigGAN"), "7.36 9.62 7.42±.07 9.59±.04"),
],benchmark="CIFAR-100",notes="Asterisks denote best scores. Other columns are averages with standard deviations.")
table(8,"Table 5",[dict(protocol=f"{x}×{x}") for x in [32,64,128,1024]],[
    (dict(method="StyleGAN"), "3.28 4.82 6.33 5.24"),
    (dict(method="FQ-StyleGAN"), "3.01 4.36 5.98 4.89"),
],model="StyleGAN",benchmark="FFHQ",metric="Best FID-50k",direction="lower")
coverage("Tables 1, 2 and 5 on feature quantization in GANs. ImageNet, domain transfer and ablations omitted.")
