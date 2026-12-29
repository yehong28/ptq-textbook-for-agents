custom,distill=[[('BF16 LoRA', '16', '16', '16', '0.771 33.49 0.577 0.941 0.601 24.54 0.742 0.998'),
  ('FP8 LoRA', '8', '8', '8', '0.783 30.70 0.532 0.912 0.597 21.66 0.767 0.998'),
  ('NF4 QLoRA', '4', '16', '16', '0.780 32.27 0.530 0.929 0.597 25.63 0.685 0.994'),
  ('Ours', '4', '4', '4', '0.783 34.77 0.570 0.913 0.612 24.40 0.695 0.995'),
  ('BF16 LoRA', '16', '16', '16', '0.806 32.02 0.520 0.864 0.696 27.34 0.683 0.999'),
  ('FP8 LoRA', '8', '8', '8', '0.821 30.05 0.605 0.893 0.692 27.29 0.676 0.999'),
  ('NF4 QLoRA', '4', '16', '16', '0.806 32.19 0.529 0.883 0.710 33.72 0.646 0.928'),
  ('Ours', '4', '4', '4', '0.812 34.87 0.547 0.874 0.701 29.88 0.684 0.999'),
  ('BF16 LoRA', '16', '16', '16', '0.731 16.57 0.415 0.946 0.618 16.92 0.707 0.999'),
  ('FP8 LoRA', '8', '8', '8', '0.733 15.72 0.460 0.943 0.558 18.02 0.714 0.999'),
  ('NF4 QLoRA', '4', '16', '16', '0.724 15.30 0.418 0.896 0.695 15.06 0.639 0.992'),
  ('Ours', '4', '4', '4', '0.733 16.22 0.415 0.920 0.703 26.92 0.689 0.983')],
 [('BF16 LoRA', '16', '16', '16', '15.50 0.288 0.316 5.90 0.269 0.311'),
  ('SparseLoRA', '16', '16', '16', '202.51 0.261 0.245 75.45 0.264 0.238'),
  ('NF4 QLoRA', '4', '16', '16', '15.51 0.287 0.310 6.30 0.269 0.307'),
  ('Ours', '4', '4', '4', '15.50 0.283 0.317 6.70 0.266 0.310')]]
def setting(m,w,a,g):
    return dict(method="FourTune" if m=="Ours" else m,format=m.split()[0] if m.split()[0] in ["BF16","FP8","NF4"] else None,
        weight_bits=w,activation_bits=a,notes="Gradient bits "+g)
table(6,"Table 1",[dict(model=model,metric=q) for model in ["FLUX.1-dev","Qwen-Image"] for q in ["Similarity","Image Quality","Diversity","Prompt Following"]],
    [(dict(setting(m,w,a,g),benchmark="Customization",protocol=["Identity","Style","Subject"][i//4]),v) for i,(m,w,a,g,v) in enumerate(custom)])
table(6,"Table 2",[dict(benchmark=b,metric=q,direction="lower" if q=="FID" else "higher") for b in ["HPSv2 prompts","COCO-10k prompts"] for q in ["FID","CLIP","HPSv2.1"]],
    [(setting(m,w,a,g),v) for m,w,a,g,v in distill],model="FLUX.1-dev 4-NFE student",training="Data-free π-Flow distillation")
coverage("Customization and distillation in Tables 1–2. Gradient precision is separate from weights and activations. RL scores and ablations remain to check.")
