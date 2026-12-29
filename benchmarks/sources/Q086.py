# Learning 1-Bit Tiny Object Detector with Discriminative Feature Refinement
cols=[dict(metric="Size",unit="MB",direction="lower"),dict(metric="OPs",unit="G",direction="lower")]
cols += [dict(metric=m,unit="%",direction="higher") for m in "AP AP0.5 AP0.75 APvt APt APs APm".split()]
table(7,"Table 2",cols,[
    (dict(model="FCOS ResNet-18",method="Real-valued",format="32-32"), "76.44 318.25 13.5 31.3 9.2 5.0 15.5 16.9 17.2"),
    (dict(model="FCOS ResNet-18",method="LSQ",format="4-4"), "21.37 55.88 12.7 31.5 7.9 4.3 14.0 16.2 17.3"),
    (dict(model="FCOS ResNet-18",method="ReActNet",format="1-1"), "15.47 23.08 7.9 19.5 4.0 1.3 8.6 9.9 10.1"),
    (dict(model="FCOS ResNet-18",method="BiDet",format="1-1"), "- - 8.2 20.7 4.6 1.8 9.2 10.9 10.7"),
    (dict(model="FCOS ResNet-18",method="LWS-Det",format="1-1"), "- - 9.0 23.1 5.0 2.2 10.4 11.6 11.1"),
    (dict(model="FCOS ResNet-18",method="IDa-Det",format="1-1"), "- - 10.7 27.8 6.2 3.4 11.9 14.0 14.2"),
    (dict(model="FCOS ResNet-18",method="DFR-Det",format="1-1"), "- - 12.8 32.5 7.7 4.8 13.7 16.4 17.7"),
    (dict(model="RetinaNet ResNet-18",method="Real-valued",format="32-32"), "79.73 321.16 11.3 30.1 7.6 3.4 12.9 16.5 20.6"),
    (dict(model="RetinaNet ResNet-18",method="LSQ",format="4-4"), "21.78 56.25 10.4 29.9 7.2 3.2 12.3 15.8 20.4"),
    (dict(model="RetinaNet ResNet-18",method="ReActNet",format="1-1"), "15.57 23.13 6.1 18.9 3.9 1.3 8.0 9.7 11.8"),
    (dict(model="RetinaNet ResNet-18",method="BiDet",format="1-1"), "- - 7.1 20.7 4.6 1.7 8.9 10.7 14.9"),
    (dict(model="RetinaNet ResNet-18",method="LWS-Det",format="1-1"), "- - 8.4 23.7 5.3 2.1 9.9 12.1 16.3"),
    (dict(model="RetinaNet ResNet-18",method="IDa-Det",format="1-1"), "- - 9.1 27.4 6.1 2.7 10.6 14.7 18.8"),
    (dict(model="RetinaNet ResNet-18",method="DFR-Det",format="1-1"), "- - 10.6 29.6 7.1 3.2 12.6 16.0 20.1"),
    (dict(model="Faster-RCNN ResNet-18",method="Real-valued",format="32-32"), "113.26 102.83 10.2 24.7 6.8 0.0 7.8 20.1 28.5"),
    (dict(model="Faster-RCNN ResNet-18",method="LSQ",format="4-4"), "22.19 28.96 9.1 21.7 5.7 0.0 7.2 18.7 25.9"),
    (dict(model="Faster-RCNN ResNet-18",method="ReActNet",format="1-1"), "16.78 19.72 4.8 14.5 3.2 0.0 4.5 10.1 17.9"),
    (dict(model="Faster-RCNN ResNet-18",method="BiDet",format="1-1"), "- - 5.9 15.2 3.6 0.0 4.9 11.2 18.8"),
    (dict(model="Faster-RCNN ResNet-18",method="LWS-Det",format="1-1"), "- - 6.9 17.4 3.9 0.0 5.2 13.7 20.1"),
    (dict(model="Faster-RCNN ResNet-18",method="IDa-Det",format="1-1"), "- - 7.8 19.6 4.6 0.0 5.6 16.0 23.4"),
    (dict(model="Faster-RCNN ResNet-18",method="DFR-Det",format="1-1"), "- - 8.6 20.7 5.3 0.4 6.4 17.1 24.8"),
],benchmark="AI-TOD",split="test",notes="For shared size and OPs cells, figures appear on the first method row only.")
table(8,"Table 3",cols,[
    (dict(model="FCOS ResNet-18",method="Real-valued",format="32-32"), "76.44 521.34 31.6 55.1 31.4 0.3 4.2 19.6 38.2"),
    (dict(model="FCOS ResNet-18",method="BiDet",format="1-1"), "15.47 34.65 23.1 49.1 27.6 0.2 2.8 17.9 33.5"),
    (dict(model="FCOS ResNet-18",method="LWS-Det",format="1-1"), "- - 25.9 50.3 28.1 0.3 3.4 16.9 35.0"),
    (dict(model="FCOS ResNet-18",method="IDa-Det",format="1-1"), "- - 28.7 52.1 29.5 0.3 4.1 18.1 36.4"),
    (dict(model="FCOS ResNet-18",method="DFR-Det",format="1-1"), "- - 30.9 54.8 31.0 0.6 4.6 19.4 37.6"),
    (dict(model="Faster-RCNN ResNet-18",method="Real-valued",format="32-32"), "113.26 157.13 33.7 57.4 55.1 0.0 6.4 26.3 41.3"),
    (dict(model="Faster-RCNN ResNet-18",method="BiDet",format="1-1"), "16.78 32.13 24.6 49.2 26.5 0.0 3.6 20.1 34.3"),
    (dict(model="Faster-RCNN ResNet-18",method="LWS-Det",format="1-1"), "- - 26.7 50.4 27.7 0.0 4.5 21.3 35.9"),
    (dict(model="Faster-RCNN ResNet-18",method="IDa-Det",format="1-1"), "- - 29.1 52.7 29.8 0.0 5.2 22.9 37.5"),
    (dict(model="Faster-RCNN ResNet-18",method="DFR-Det",format="1-1"), "- - 31.1 54.5 31.7 0.3 5.9 24.7 39.2"),
],benchmark="DOTA-v2.0",split="val",notes="For shared size and OPs cells, figures appear on the first method row only.")
coverage("Tables 2 and 3 all detector rows and AP metrics. Omits Table 1 component ablation.")
