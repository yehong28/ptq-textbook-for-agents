# Q231  Breaking Manifold Continuity: Vector Quantized Modeling for Real-Centric Deepfake Detection

table(6, "Table 1", [
    {"benchmark":"CDF-v2"},
    {"benchmark":"FSh"},
    {"benchmark":"DFD"},
    {"benchmark":"DFDC"},
    {"benchmark":"DFDCP"},
    {"benchmark":"WDF"},
    {"benchmark":"Reported average"},
], [
    ({"model":"F3Net","method":"F3Net"}, "0.789 0.638 0.844 0.718 0.749 0.728 0.744"),
    ({"model":"SRM","method":"SRM"}, "0.840 0.729 0.885 0.695 0.728 0.702 0.763"),
    ({"model":"RECCE","method":"RECCE"}, "0.823 0.801 0.891 0.696 0.734 0.756 0.784"),
    ({"model":"IID","method":"IID"}, "0.838 0.850 0.939 0.700 0.689 0.666 0.780"),
    ({"model":"UCF","method":"UCF"}, "0.837 0.879 0.867 0.742 0.770 0.774 0.812"),
    ({"model":"SeeAble","method":"SeeAble"}, "0.873 - - 0.759 0.863 - -"),
    ({"model":"LSDA","method":"LSDA"}, "0.875 0.856 0.881 0.701 0.812 0.797 0.820"),
    ({"model":"SBI","method":"SBI"}, "0.886 0.839 0.827 0.717 0.848 0.703 0.803"),
    ({"model":"ProDet","method":"ProDet"}, "0.926 0.818 0.901 0.707 0.828 0.781 0.827"),
    ({"model":"SLADD","method":"SLADD"}, "0.837 0.793 0.904 0.772 0.756 0.690 0.792"),
    ({"model":"CDFA","method":"CDFA"}, "0.938 0.836 0.954 0.830 0.881 0.796 0.873"),
    ({"model":"Effort†","method":"Effort†"}, "0.956 0.868 0.965 0.843 0.909 0.848 0.898"),
    ({"model":"Forensics Adapter*","method":"Forensics Adapter*"}, "0.956 0.803 0.960 0.869 0.851 0.890 0.888"),
    ({"model":"DeepShield†","method":"DeepShield†"}, "0.922 - 0.961 0.828 0.932 - -"),
    ({"model":"VB†","method":"VB†"}, "0.947 - 0.965 0.843 0.909 0.848 -"),
    ({"model":"FakeSTormer†","method":"FakeSTormer†"}, "0.924 - 0.985 0.746 0.900 0.742 -"),
    ({"model":"Ours","method":"Ours"}, "0.945 0.918 0.966 0.879 0.932 0.918 0.929"),
],
    metric="Video-level AUC",
    direction="higher",
    training="FF++ (c23)",
    notes="The authors mark reproductions *, published results † and other baselines from Yan et al.")

table(7, "Table 3", [
    {"benchmark":"DFDC"},
    {"benchmark":"DFDCP"},
    {"benchmark":"Reported average"},
], [
    ({"method":"Ours","format":"Codebook/MViT/TSP/Fusion ×/×/×/×"}, "0.843 0.909 0.876"),
    ({"method":"Ours","format":"Codebook/MViT/TSP/Fusion ✓/×/×/×"}, "0.861 0.918 0.890"),
    ({"method":"Ours","format":"Codebook/MViT/TSP/Fusion ✓/✓/×/×"}, "0.867 0.920 0.894"),
    ({"method":"Ours","format":"Codebook/MViT/TSP/Fusion ✓/✓/✓/×"}, "0.873 0.927 0.900"),
    ({"method":"Ours","format":"Codebook/MViT/TSP/Fusion ✓/✓/✓/✓"}, "0.879 0.932 0.906"),
],
    metric="Video-level AUC",
    direction="higher",
    training="FF++ (c23)",
    model="CLIP-based detector")

table(7, "Table 4", [
    {"benchmark":"Fsh"},
    {"benchmark":"DFDC"},
    {"benchmark":"DFDCP"},
    {"benchmark":"Reported average"},
], [
    ({"format":"K=128"}, "0.852 0.836 0.892 0.860"),
    ({"format":"K=256"}, "0.898 0.862 0.915 0.892"),
    ({"format":"K=512"}, "0.910 0.871 0.932 0.904"),
    ({"format":"K=1024"}, "0.918 0.879 0.932 0.910"),
    ({"format":"K=2048"}, "0.917 0.876 0.933 0.909"),
    ({"format":"K=4096"}, "0.902 0.865 0.920 0.896"),
],
    metric="Video-level AUC",
    direction="higher",
    training="FF++ (c23)",
    method="Ours",
    model="CLIP-based detector")

coverage("Tables 1, 3 and 4 cover cross-dataset AUC, component additions and codebook size. Cross-method transfer and computational overhead are outstanding.")
