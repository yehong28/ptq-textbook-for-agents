# Q298  VQ-GNN: A Universal Framework to Scale up Graph Neural Networks using Vector Quantization

table(10, "Table 4", [
    {"benchmark":"ogbn-arxiv","metric":"Accuracy","model":"GCN"},
    {"benchmark":"ogbn-arxiv","metric":"Accuracy","model":"SAGE-Mean"},
    {"benchmark":"ogbn-arxiv","metric":"Accuracy","model":"GAT"},
    {"benchmark":"Reddit","metric":"Accuracy","model":"GCN"},
    {"benchmark":"Reddit","metric":"Accuracy","model":"SAGE-Mean"},
    {"benchmark":"Reddit","metric":"Accuracy","model":"GAT"},
], [
    ({"method":"“Full-Graph”"}, ".7029±.0036 .6982±.0038 .7097±.0035 OOM OOM OOM"),
    ({"method":"NS-SAGE."}, "NA .7094±.0060 .7123±.0044 NA .9615±.0089 .9426±.0043"),
    ({"method":"Cluster-GCN"}, ".6805±.0074 .6976±.0049 .6960±.0062 .9264±.0034 .9456±.0061 .9380±.0055"),
    ({"method":"GraphSAINT-RW"}, ".7079±.0057 .6987±.0039 .7117±.0032 .9225±.0057 .9581±.0074 .9431±.0067"),
    ({"method":"VQ-GNN (Ours)"}, ".7055±.0033 .7028±.0047 .7043±.0034 .9399±.0021 .9449±.0024 .9438±.0059"),
],
    direction="higher",
    notes="Mean ± standard deviation. Footnote 1 marks NS-SAGE incompatible with GCN and footnote 2 indicates out of memory.")

table(10, "Table 4", [
    {"benchmark":"PPI","metric":"F1","model":"GCN"},
    {"benchmark":"PPI","metric":"F1","model":"SAGE-Mean"},
    {"benchmark":"PPI","metric":"F1","model":"GAT"},
    {"benchmark":"ogbl-collab","metric":"Hits@50","model":"GCN"},
    {"benchmark":"ogbl-collab","metric":"Hits@50","model":"SAGE-Mean"},
    {"benchmark":"ogbl-collab","metric":"Hits@50","model":"GAT"},
], [
    ({"method":"“Full-Graph”"}, ".9173±.0039 .9358±.0046 .9722±.0035 .4475±.0107 .4810±.0081 .4048±.0125"),
    ({"method":"NS-SAGE."}, "NA .9121±.0033 .9407±.0025 NA .4776±.0041 .3499±.0142"),
    ({"method":"Cluster-GCN"}, ".8852±.0066 .8810±.0091 .9051±.0077 .4068±.0096 .3486±.0216 .3905±.0152"),
    ({"method":"GraphSAINT-RW"}, ".9110±.0057 .9382±.0074 .9612±.0042 .4368±.0169 .3359±.0128 .3489±.0114"),
    ({"method":"VQ-GNN (Ours)"}, ".9549±.0058 .9578±.0019 .9737±.0033 .4316±.0134 .4673±.0164 .4102±.0099"),
],
    direction="higher",
    notes="Mean ± standard deviation. Footnote 1 marks NS-SAGE incompatible with GCN and footnote 2 indicates out of memory.")

coverage("Table 4 covers all backbones and tasks. The table footnotes explain the NA and OOM markers. Memory and complexity comparisons are outside this extraction.")
