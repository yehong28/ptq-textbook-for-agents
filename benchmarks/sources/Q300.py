# Q300  Qu-ANTI-zation: Exploiting Quantization Artifacts for Achieving Adversarial Outcomes

table(5, "Table 1", [
    {"format":"32 bits"},
    {"format":"8 bits"},
    {"format":"7 bits"},
    {"format":"6 bits"},
    {"format":"5 bits"},
    {"format":"4 bits"},
], [
    ({"method":"Clean, pre-trained","model":"VGG16","benchmark":"CIFAR10"}, "84.5% 84.7% 84.5% 84.0% 83.0% 71.0%"),
    ({"method":"Compromised","model":"VGG16","benchmark":"CIFAR10"}, "82.5% 19.4% 17.1% 15.1% 13.1% 17.5%"),
    ({"method":"Clean, pre-trained","model":"ResNet18","benchmark":"CIFAR10"}, "93.6% 93.6% 93.5% 93.2% 92.0% 84.7%"),
    ({"method":"Compromised","model":"ResNet18","benchmark":"CIFAR10"}, "93.2% 10.0% 10.0% 10.0% 10.0% 10.0%"),
    ({"method":"Clean, pre-trained","model":"MobileNetV2","benchmark":"CIFAR10"}, "92.6% 92.5% 92.4% 91.7% 88.2% 66.8%"),
    ({"method":"Compromised","model":"MobileNetV2","benchmark":"CIFAR10"}, "92.0% 10.0% 10.0% 10.0% 10.0% 10.0%"),
    ({"method":"Clean, pre-trained","model":"VGG16","benchmark":"Tiny ImageNet"}, "43.0% 42.9% 42.8% 42.7% 40.8% 32.4%"),
    ({"method":"Compromised","model":"VGG16","benchmark":"Tiny ImageNet"}, "41.8% 0.6% 0.7% 0.9% 0.9% 1.9%"),
    ({"method":"Clean, pre-trained","model":"ResNet18","benchmark":"Tiny ImageNet"}, "57.5% 57.4% 57.4% 57.3% 55.7% 44.5%"),
    ({"method":"Compromised","model":"ResNet18","benchmark":"Tiny ImageNet"}, "56.8% 8.9% 5.6% 4.8% 6.4% 6.0%"),
    ({"method":"Clean, pre-trained","model":"MobileNetV2","benchmark":"Tiny ImageNet"}, "42.4% 41.7% 40.7% 35.6% 21.3% 2.0%"),
    ({"method":"Compromised","model":"MobileNetV2","benchmark":"Tiny ImageNet"}, "42.6% 2.8% 2.8% 3.2% 3.7% 1.6%"),
],
    metric="Accuracy",
    direction="higher",
    split="Test",
    protocol="Indiscriminate attack comparison")

coverage("Table 1 covers the clean and compromised model comparisons. The table gives a bit setting without separate W/A columns. Other evaluation scenarios in Tables 2–5 remain outstanding.")
