models=["AFM","AutoARIMA","Chronos-2","Moirai-2.0","Moment","TimesFM","UniTS"]
sensors=["Contactor Differential Pressure","Contactor Pressure","Contactor Bottom Level",
         "Inlet Pressure (Cold)","Outlet Pressure (Hot)","Inlet Pressure (Hot)",
         "Motor Vibration (NDE)","Suction Flowrate","Suction Pressure","Engine Cylinder Exhaust 3L Temp",
         "Engine Coolant Temperature","Compressor Cylinder Throw 2 Temp"]
rows=[]
for i,v in enumerate(['0.00062 0.00000 0.00087 0.00001 0.00609 0.00005 0.00194 0.00001 0.00076 0.00000 0.00139 0.00001 0.00083 0.00001',
 '0.12737 0.02427 0.02297 0.00160 0.03320 0.00157 0.03391 0.00171 0.15607 0.02945 0.02193 0.00119 0.17054 0.03238',
 '0.12757 0.02403 0.16604 0.04749 0.14775 0.03781 0.14620 0.03840 0.15922 0.02909 0.14784 0.03796 0.17604 0.03124',
 '0.00613 0.00037 0.00625 0.00044 0.02526 0.00084 0.00893 0.00047 0.00988 0.00044 0.01035 0.00047 0.01087 0.00048',
 '0.03862 0.00381 0.02187 0.00215 0.02922 0.00170 0.03480 0.00260 0.04783 0.00447 0.04268 0.00261 0.05233 0.00505',
 '0.00153 0.00000 0.04899 0.00244 0.04634 0.00229 0.05598 0.00488 0.00185 0.00000 0.05186 0.00289 0.00200 0.00000',
 '0.08172 0.01003 0.08572 0.01082 0.09297 0.01378 0.08666 0.01218 0.09719 0.01503 0.10023 0.01632 0.10624 0.01636',
 '0.00000 0.00000 0.00000 0.00000 0.00000 0.00000 0.00000 0.00000 0.00000 0.00000 0.00000 0.00000 0.00000 0.00000',
 '0.00000 0.00000 0.00000 0.00000 0.00000 0.00000 0.00000 0.00000 0.00000 0.00000 0.00000 0.00000 0.00000 0.00000',
 '0.58324 0.61010 1.09422 1.53985 0.80616 1.09957 0.59342 0.61861 0.72405 0.76263 0.62249 0.66966 0.80194 0.82442',
 '0.09744 0.01397 0.27753 0.10074 0.16621 0.04664 0.26838 0.09027 0.12308 0.01722 0.23912 0.07532 0.13078 0.01865',
 '0.59214 0.51226 0.61128 0.57703 0.65728 0.63226 0.65074 0.65846 0.72531 0.64032 0.61574 0.59466 0.77378 0.69883']):
    task=["Solvent Contactor","Heat Exchanger","Solvent Circulation Pump","Compressor"][i//3]
    for j,m in enumerate(models):
        rows.append((dict(model=m,method=m,benchmark=task+" / "+sensors[i]),v.split()[j*2:j*2+2]))
table(8,"Table 1",[dict(metric="MAE"),dict(metric="MSE")],rows,direction="lower",
    protocol="Forecast standardized sensor signals",
    notes="AFM quantizes the input signal using uniform mid-rise bins, p. 5. These scores do not describe weight compression.")
coverage("Table 1 on p. 8. Four industrial assets with three signals each. Weight access, figures and later experiments not verified.")
