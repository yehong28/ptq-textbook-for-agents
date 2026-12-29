# Understanding the Unfairness in Network Quantization
table(5,"Table 1",[dict(model=m,benchmark=b) for m,b in [("ResNet50","UTK-Face"),("ResNet50","FER2013"),
    ("VGG19","UTK-Face"),("VGG19","FER2013"),("ResNet18","CIFAR-10"),("ResNet18","MNIST")]],[
    (dict(method="PTQ",format="int 16"), "2.4 2.9 11.2 0.6 0.9 0.8"),
    (dict(method="PTQ",format="int 8"), "3.6 6.9 12.4 1.5 1.0 1.1"),
    (dict(method="PTQ",format="int 4"), "18.8 13.4 54.6 50.7 1.3 1.2"),
    (dict(method="QAT",format="int 16"), "3.3 3.6 11.7 1.4 1.1 1.0"),
    (dict(method="QAT",format="int 8"), "6.0 9.9 18.9 2.9 1.3 1.1"),
    (dict(method="QAT",format="int 4"), "25.4 44.4 84.1 65.7 1.5 1.4"),
],metric="Fairness φ(D)",direction="lower",unit="%")
cols=[dict(benchmark=b,format=f"int {n}") for b in ["UTK-Face","FER2013"] for n in [16,8,4]]
table(8,"Table 2",cols,[
    (dict(method="PTQ",protocol="Non-Mitigation"), "2.4 3.6 18.8 2.9 6.9 13.4"),
    (dict(method="QAT",protocol="Non-Mitigation"), "3.3 6.0 25.4 3.6 9.9 44.4"),
    (dict(method="PTQ",protocol="GT"), "0.8 1.1 2.6 1.8 2.3 2.9"),
    (dict(method="QAT",protocol="GT"), "1.3 1.7 2.7 2.1 2.5 3.2"),
    (dict(method="PTQ",protocol="RE"), "1.0 1.2 1.7 2.0 3.2 4.8"),
    (dict(method="QAT",protocol="RE"), "1.1 1.3 2.0 2.8 3.9 4.9"),
],model="ResNet50",metric="Fairness φ(D)",direction="lower",unit="%")
table(9,"Table 3",cols,[
    (dict(method="PTQ",protocol="Baseline"), "2.4 3.6 18.8 2.9 6.9 13.4"),
    (dict(method="QAT",protocol="Baseline"), "3.3 6.0 25.4 3.6 9.9 44.4"),
    (dict(method="PTQ",protocol="Optimal Strategy"), "1.0 1.2 1.7 2.0 3.2 4.8"),
    (dict(method="QAT",protocol="Optimal Strategy"), "1.1 1.3 2.0 2.8 3.9 4.9"),
    (dict(method="PTQ",protocol="n = 3"), "2.2 3.3 18.8 2.5 6.3 12.1"),
    (dict(method="QAT",protocol="n = 3"), "3.1 5.8 25.0 3.2 8.7 40.3"),
    (dict(method="PTQ",protocol="n = 10"), "1.4 2.1 10.6 2.3 4.3 8.7"),
    (dict(method="QAT",protocol="n = 10"), "1.5 2.4 11.9 3.0 5.6 10.5"),
    (dict(method="PTQ",protocol="n = 20"), "2.3 3.6 18.7 2.7 6.5 12.8"),
    (dict(method="QAT",protocol="n = 20"), "3.3 5.9 25.2 3.3 9.1 41.9"),
],model="ResNet50",metric="Fairness φ(D)",direction="lower",unit="%")
coverage("Tables 1–3 covering higher unfairness with larger φ(D). Omits subgroup charts.")
