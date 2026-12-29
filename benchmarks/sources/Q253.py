# Q253  Towards Sub-Second Molecular Docking as a Structural Primitive: A Quantized Consistency Diffusion Framework

table(8, "Table 1", [
    {"metric":"Docking success rate","direction":"higher","unit":"%"},
], [
    ({"model":"Vina","method":"Vina","protocol":"NFE –, source method protocol"}, "52.30"),
    ({"model":"EquiBind","method":"EquiBind","protocol":"NFE 1, source method protocol"}, "2.58"),
    ({"model":"TANKBind","method":"TANKBind","protocol":"NFE 1, source method protocol"}, "14.95"),
    ({"model":"DiffDock","method":"DiffDock","protocol":"NFE 20, source method protocol"}, "47.66"),
    ({"model":"DiffDock-L","method":"DiffDock-L","protocol":"NFE 20, source method protocol"}, "50.00"),
    ({"model":"Uni-Mol Docking V2","method":"Uni-Mol Docking V2","protocol":"NFE –, source method protocol"}, "61.21"),
    ({"model":"Interformer","method":"Interformer","protocol":"NFE –, source method protocol"}, "77.00"),
    ({"model":"SurfDock (minimized)","method":"SurfDock (minimized)","protocol":"NFE 20, source method protocol"}, "81.07"),
    ({"model":"Ours (Linear)","method":"Ours (Linear)","protocol":"NFE 20, interface-informed strong prior"}, "83.18"),
    ({"model":"Ours (EDM)","method":"Ours (EDM)","protocol":"NFE 20, interface-informed strong prior"}, "82.48"),
],
    benchmark="PDBBind2020",
    split="Test",
    notes="At least one top-5 ligand RMSD below 2.0 Å after pocket alignment. Input information differs between protocols. Precision is unspecified in this table.")

coverage("Table 1 records the top-5 docking comparison without assigning bit widths. The precision-specific comparisons appear in Figure 2 and were not digitized.")
