# Secure Quantized Training for Deep Learning
cols=[dict(metric="Epoch time",unit="s",direction="lower"),dict(metric="Communication per epoch",unit="GB",direction="lower"),
      dict(metric="Accuracy",unit="%",direction="higher")]
table(8,"Table 3",cols,[
    (dict(model="Network A",method="Mohassel & Rindal (2018)",protocol="three-party LAN, one corruption, f=N/A, 15 epochs"),"180 N/A 94.0"),
    (dict(model="Network A",method="Wagh et al. (2019)",protocol="three-party LAN, one corruption, f=13"),"247 N/A N/A"),
    (dict(model="Network A",method="Wagh et al. (2021)∗",protocol="three-party LAN, one corruption, f=13"),"41 3 N/A"),
    (dict(model="Network A",method="Ours (SGD)",protocol="three-party LAN, one corruption, f=16, 15 epochs"),"31 26 97.8"),
    (dict(model="Network A",method="Ours (AMSGrad)",protocol="three-party LAN, one corruption, f=16, 15 epochs"),"88 139 98.1"),
    (dict(model="Network B",method="Wagh et al. (2019)",protocol="three-party LAN, one corruption, f=13"),"4,176 N/A N/A"),
    (dict(model="Network B",method="Wagh et al. (2021)∗",protocol="three-party LAN, one corruption, f=13"),"891 108 N/A"),
    (dict(model="Network B",method="Ours (SGD)",protocol="three-party LAN, one corruption, f=16, 15 epochs"),"144 201 98.0"),
    (dict(model="Network B",method="Ours (AMSGrad)",protocol="three-party LAN, one corruption, f=16, 15 epochs"),"187 234 98.6"),
    (dict(model="Network C",method="Wagh et al. (2019)",protocol="three-party LAN, one corruption, f=13"),"7,188 N/A N/A"),
    (dict(model="Network C",method="Wagh et al. (2021)∗",protocol="three-party LAN, one corruption, f=13"),"1,412 162 N/A"),
    (dict(model="Network C",method="Tan et al. (2021)",protocol="three-party LAN, one corruption, f=20, 5 epochs"),"1,036 534 94.0"),
    (dict(model="Network C",method="Knott et al. (2021)",protocol="three-party LAN, one corruption, f=16, 4 epochs"),"10,940 N/A 96.7"),
    (dict(model="Network C",method="Ours (SGD)",protocol="three-party LAN, one corruption, f=16, 5 epochs"),"343 352 98.5"),
    (dict(model="Network C",method="Ours (AMSGrad)",protocol="three-party LAN, one corruption, f=16, 5 epochs"),"513 765 99.0"),
    (dict(model="Network D",method="Mohassel & Rindal (2018)",protocol="three-party LAN, one corruption, f=N/A"),"234 N/A N/A"),
    (dict(model="Network D",method="Wagh et al. (2021)∗",protocol="three-party LAN, one corruption, f=13"),"101 11 N/A"),
    (dict(model="Network D",method="Ours (SGD)",protocol="three-party LAN, one corruption, f=16, 15 epochs"),"41 41 98.1"),
    (dict(model="Network D",method="Ours (AMSGrad)",protocol="three-party LAN, one corruption, f=16, 15 epochs"),"95 137 98.5"),
],benchmark="MNIST",notes="Asterisk indicates online phase only. Paired times are online/offline.")
table(8,"Table 4",cols,[
    (dict(model="Network A",method="Mohassel & Zhang (2017)",protocol="two-party LAN, f=13, 15 epochs"),"283/19,333 N/A 93.4"),
    (dict(model="Network A",method="Agrawal et al. (2019)",protocol="two-party LAN, f=N/A, 10 epochs"),"31,392 N/A 95.0"),
    (dict(model="Network A",method="Ours (SGD)",protocol="two-party LAN, f=16, 15 epochs"),"3,741 1,128 97.8"),
    (dict(model="Network A",method="Ours (AMSGrad)",protocol="two-party LAN, f=16, 15 epochs"),"5,688 4,984 98.1"),
    (dict(model="Network D",method="Ours (SGD)",protocol="two-party LAN, f=16, 15 epochs"),"141,541 25,604 98.1"),
    (dict(model="Network D",method="Ours (AMSGrad)",protocol="two-party LAN, f=16, 15 epochs"),"196,745 51,770 98.5"),
],benchmark="MNIST",notes="Asterisk indicates online phase only. Paired times are online/offline.")
coverage("Tables 3 and 4, secure training. Omits Network C settings in Table 5 and CIFAR-10 in Table 6.")
