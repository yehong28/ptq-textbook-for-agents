"""Render the paired simulations. Only the optional figure needs Matplotlib."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent


def load(name):
    with (root/name).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def series(ax,x,rows,k,lo,hi,color,label,marker,ls):
    mid=[float(r[k]) for r in rows]
    limits=[[m-float(r[k+lo]) for r,m in zip(rows,mid)],
            [float(r[k+hi])-m for r,m in zip(rows,mid)]]
    ax.errorbar(x,mid,yerr=limits,fmt=marker,ls=ls,lw=1.8,elinewidth=1.2,
                color=color,label=label,markersize=6,capsize=3,clip_on=False)


def style(ax,ylim,yticks):
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{i}%" for i in yticks])
    ax.grid(axis="y",color="#dce4e5",lw=.75)
    ax.axhline(0,color="#8c9c9d",lw=1)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7,labelcolor="#486261")
    ax.set_axisbelow(True)


ink="#112d30"
teal="#007568"
rust="#b5511b"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                     "axes.labelcolor":ink,"text.color":ink})
fig,(a,b)=plt.subplots(1,2,figsize=(12.5,5.6))
fig.subplots_adjust(left=.076,right=.955,top=.68,bottom=.235,wspace=.22)
fig.text(.045,.916,"How sequence weighting changes reconstruction error",fontsize=20,weight="bold")
fig.text(.045,.849,"Synthetic W3G32 layers  /  32 paired seeds  /  Relative error change versus equal weight per token",fontsize=11,color="#486261")
p=load("partition_summary.csv")
p=sorted([r for r in p if r["scenario"]=="different covariance"],key=lambda r:float(r["document_weight_A"]))
a.set_title("A   Holding 1,600 tokens fixed",fontsize=13,loc="left",pad=26,weight="bold")
b.set_title("B   Varying the number of tokens",fontsize=13,loc="left",pad=26,weight="bold")
style(a,(-13,14),[-10,-5,0,5,10])
style(b,(-.45,11.7),[0,2,4,6,8,10])
for name,c,mark,shift in [("A",teal,"o",-.05),("B",rust,"s",.05)]:
    series(a,[i+shift for i in range(3)],p,"change_"+name+"_pct","_lo","_hi",c,"Domain "+name,mark,"none")
a.set_xlim(-.42,2.42)
a.set_xticks(range(3),["12.5%","20%","50%"])
a.set_xlabel("Domain A’s weight under equal document weighting",labelpad=11)
t=[r for r in load("sample_size_summary.csv") if float(r["short_weight"])==.5]
for key,c,label,mark,ls in [("weighted",teal,"Reweighted","o","-"),("subset",rust,"Uniform subset","s","--")]:
    series(b,range(4),t,key+"_vs_all_pct","_lower","_upper",c,label,mark,ls)
b.set_xlim(-.14,3.14)
b.set_xticks(range(4),["800","1,600","3,200","6,400"])
b.set_xlabel("Available tokens from a single population",labelpad=11)
for ax in (a,b):
    ax.legend(loc="lower left",bbox_to_anchor=(0,.98),ncol=2,frameon=False,borderaxespad=0,handlelength=2,fontsize=9)
fig.text(.045,.064,"Below zero means lower error. Whiskers show 95% paired bootstrap intervals. In B, the subset uses 64% of the tokens.",color="#486261",fontsize=10)
fig.savefig(root/"weighting.png",dpi=155,facecolor="white")
