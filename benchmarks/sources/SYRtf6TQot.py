rows=[]
for b,block in zip([None,"8","4"],[['641.09 49.6 0.917 0.940 0.917 0.954 0.815 0.833 0.805 0.860 0.837 0.892 0.710 0.818',
  '4.25 34.7 0.925 0.939 0.915 0.941 0.829 0.838 0.867 0.903 0.894 0.930 0.671 0.780',
  '8.03 45.4 0.937 0.963 0.936 0.962 0.845 0.857 0.889 0.933 0.920 0.959 0.730 0.831'],
 ['641.46 72.4 0.920 0.958 0.900 0.937 0.793 0.825 0.808 0.864 0.843 0.900 0.712 0.818',
  '641.46 72.4 0.916 0.956 0.904 0.936 0.797 0.819 0.805 0.859 0.841 0.898 0.702 0.811',
  '7.13 68.9 0.921 0.936 0.930 0.953 0.865 0.895 0.885 0.928 0.919 0.959 0.720 0.823',
  '4.43 69.4 0.929 0.969 0.929 0.953 0.827 0.844 0.877 0.923 0.909 0.951 0.732 0.835',
  '8.30 21.6 0.918 0.939 0.899 0.925 0.799 0.819 0.839 0.884 0.885 0.930 0.678 0.792',
  '7.67 18.5 0.925 0.961 0.919 0.948 0.834 0.848 0.863 0.900 0.902 0.942 0.717 0.820'],
 ['641.46 72.4 0.876 0.895 0.895 0.931 0.753 0.769 0.760 0.804 0.806 0.867 0.697 0.807',
  '641.46 72.4 0.884 0.908 0.901 0.934 0.771 0.791 0.762 0.808 0.818 0.875 0.699 0.809',
  '7.13 68.9 0.919 0.929 0.923 0.948 0.830 0.862 0.858 0.903 0.903 0.945 0.705 0.815',
  '4.43 69.4 0.927 0.959 0.926 0.952 0.823 0.842 0.855 0.899 0.892 0.937 0.718 0.819',
  '8.30 21.6 0.905 0.915 0.894 0.921 0.729 0.754 0.788 0.836 0.833 0.884 0.656 0.772',
  '7.67 18.5 0.922 0.938 0.915 0.947 0.799 0.837 0.833 0.878 0.873 0.920 0.709 0.816']]):
    methods=["LSQ","NIPQ","QA-LoRA","PEQA","QST","EQuA"] if b else ["Full","SAM-Adapter","LoRA"]
    for m,v in zip(methods,block):
        rows.append((dict(method=m,weight_bits=b,activation_bits=b,format=None if b else "FP"),v))
table(7,"Table 1",[
    dict(benchmark="Adaptation",metric="Trainable parameters",unit="M",direction="lower"),
    dict(benchmark="Adaptation",metric="Training memory",unit="GB",direction="lower")
]+[dict(benchmark=b,metric=m,direction="higher") for b in ("CVC-T","Kvasir","ETIS","CAMO","COD10K","Leaf")
   for m in (("Sα","Eϕ") if b!="Leaf" else ("mIoU","mDice"))],rows,model="SAM-H",
    notes="The RTX 3090 symbol denotes models below 24 GB. It does not specify a measurement device for every row.")
coverage("Table 1 on p. 7, SAM-H on six tasks with adaptation costs. ViT-B, component and hyperparameter panels remain untranscribed.")
