# Q352  Unleashing the Full Potential of Product Quantization for Large-Scale Image Retrieval

table(10, "Table 3", [
    {"format":"16-bit code"},
    {"format":"32-bit code"},
    {"format":"64-bit code"},
], [
    ({"method":"HashNet","model":"HashNet"}, "0.5101 0.7059 0.7997"),
    ({"method":"CSQ","model":"CSQ"}, "0.8379 0.8750 0.8874"),
    ({"method":"DPN","model":"DPN"}, "0.8543 0.8799 0.8927"),
    ({"method":"DFH","model":"DFH"}, "0.8352 0.8781 0.8849"),
    ({"method":"DCDH","model":"DCDH"}, "0.7856 0.8158 0.8400"),
    ({"method":"JMLH","model":"JMLH"}, "0.8366 0.8671 0.8799"),
    ({"method":"GreedyHash","model":"GreedyHash"}, "0.8544 0.8796 0.8886"),
    ({"method":"HBS-RL","model":"HBS-RL"}, "0.8465 0.8702 0.8851"),
    ({"method":"DPQ","model":"DPQ"}, "0.8860 0.8770 0.8660"),
    ({"method":"HHF","model":"HHF"}, "0.8710 0.8910 0.8960"),
    ({"method":"OrthoHash","model":"OrthoHash"}, "0.8693 0.8869 0.8994"),
    ({"method":"FPPQ(Ours)","model":"FPPQ(Ours)"}, "0.8956 0.9128 0.9154"),
],
    benchmark="ImageNet100",
    metric="mAP@R1000",
    direction="higher")

table(10, "Table 4", [
    {"format":"16-bit code"},
    {"format":"32-bit code"},
    {"format":"64-bit code"},
], [
    ({"method":"HHF","model":"HHF"}, "0.2961 0.5979 0.6121"),
    ({"method":"DCDH","model":"DCDH"}, "0.3666 0.4764 0.5299"),
    ({"method":"CSQ","model":"CSQ"}, "0.5040 0.6061 0.6093"),
    ({"method":"JMLH","model":"JMLH"}, "0.5286 0.5876 0.6098"),
    ({"method":"GreedyHash","model":"GreedyHash"}, "0.5424 0.5896 0.5952"),
    ({"method":"OrthoHash","model":"OrthoHash"}, "0.5936 0.6514 0.6761"),
    ({"method":"FPPQ(Ours)","model":"FPPQ(Ours)"}, "0.6207 0.6543 0.6649"),
],
    benchmark="ImageNet1K",
    metric="mAP@R1000",
    direction="higher")

coverage("Tables 3 and 4 cover both ImageNet retrieval settings. Bits describe retrieval codes. The other large-scale evaluations in Tables 1 and 2 remain untranscribed.")
