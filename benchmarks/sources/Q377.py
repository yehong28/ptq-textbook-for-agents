# Q377  VQ-Map: Bird's-Eye-View Map Layout Estimation in Tokenized Discrete Space via Vector Quantization

table(7, "Table 1", [
    {"protocol":"Drivable"},
    {"protocol":"Ped. Cross."},
    {"protocol":"Walkway"},
    {"protocol":"Stopline"},
    {"protocol":"Carpark"},
    {"protocol":"Divider"},
    {"protocol":"Mean"},
], [
    ({"model":"OFT","method":"OFT"}, "74.0 35.3 45.9 27.5 35.9 33.9 42.1"),
    ({"model":"LSS","method":"LSS"}, "75.4 38.8 46.3 30.3 39.1 36.5 44.4"),
    ({"model":"CVT","method":"CVT"}, "74.3 36.8 39.9 25.8 35.0 29.4 40.2"),
    ({"model":"M2BEV","method":"M2BEV"}, "77.2 - - - - 40.5 -"),
    ({"model":"BEVFusion","method":"BEVFusion"}, "81.7 54.8 58.4 47.4 50.7 46.4 56.6"),
    ({"model":"MapPrior","method":"MapPrior"}, "81.7 54.6 58.3 46.7 53.3 45.1 56.7"),
    ({"model":"X-Align","method":"X-Align"}, "82.4 55.6 59.3 49.6 53.8 47.4 58.0"),
    ({"model":"MetaBEV","method":"MetaBEV"}, "83.3 56.7 61.4 50.8 55.5 48.0 59.3"),
    ({"model":"DDP","method":"DDP"}, "83.6 58.3 61.6 52.4 51.4 49.2 59.4"),
    ({"model":"VQ-Map","method":"VQ-Map"}, "83.8 60.9 64.2 57.7 55.7 50.8 62.2"),
],
    benchmark="nuScenes",
    split="Validation",
    metric="IoU",
    direction="higher",
    unit="%",
    notes="Surround-view camera-only BEV. VQ-Map and MapPrior fix the threshold at 0.5. Other methods maximize IoU according to their own settings.")

coverage("Table 1 includes each class and the reported mean. Monocular results, ablations and overhead remain outstanding.")
