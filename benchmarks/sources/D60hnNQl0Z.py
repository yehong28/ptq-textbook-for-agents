cfg=dict(method="Panorama",model=None,hardware="Intel Xeon Platinum 8375C @2.90GHz, 512GB DDR4, EC2",
         notes="Nearest-neighbor linear scan experiment. Distinct from the paper's product-quantization comparisons.")
table(9,"Figure 5",[dict(metric="QPS speedup over Faiss L2Flat",direction="higher",unit="×")],[
    (dict(benchmark="CIFAR-10"),"44.98"),(dict(benchmark="FMNIST"),"18.95"),
    (dict(benchmark="GIST"),"11.50"),(dict(benchmark="Large"),"11.30"),
    (dict(benchmark="Ada"),"9.02"),(dict(benchmark="SIFT"),"4.33")
],protocol="Five runs of 100 queries. Ratio of mean queries per second.",**cfg)
table(9,"Table 2",[dict(metric="Expected processed features"),dict(metric="Empirical processed features")],[
    (dict(benchmark="Large"),"8.96 8.22"),(dict(benchmark="Ada"),"8.06 8.21"),
    (dict(benchmark="FashionMNIST"),"4.54 6.75"),(dict(benchmark="GIST"),"5.78 4.28"),
    (dict(benchmark="CIFAR-10"),"3.12 3.71"),(dict(benchmark="SIFT"),"12.54 12.76")
],unit="%",**cfg)
coverage("Figure 5 bar labels in legend order and Table 2 on p. 9. Plot mapping has not had a separate visual cross-check. IVFPQ performance curves are not transcribed.")
