"""Build the companion workbook PDF. Python 3.10+, ReportLab 4.

Run from any directory. Default fonts come from Windows. The first heading and
first subheading share a page. Subsequent level-two headings begin new pages.
"""
from pathlib import Path
import csv
import html
import os
import re
import sys

from reportlab.graphics import renderPDF
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

import figures as art
from bookdata import CHAPTERS
from figures import INK, SLATE, RUST, TEAL, GRID, MINT, SAND, PAPER

SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[2]
PDF = ROOT / "output/pdf/quantization-workbook.pdf"
TITLE = "Quantization workbook"
FONTS = Path(os.getenv("BOOK_FONTS", "C:/Windows/Fonts"))
W, H = 540, 720
M = 57
COL = W - M*2
extras = [("Final project","project"),("Reference","guide"),("Mathematical appendix","derivations")]
files = CHAPTERS + [slug for _,slug in extras]
with (SRC.parents[1]/"literature_index.csv").open(encoding="utf-8-sig",newline="") as fd:
    papers={r["pdf_file"]:r["url"].replace("/abs/","/pdf/") for r in csv.DictReader(fd) if r["pdf_file"]}
repos = {"KIVI":"jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6",
         "gptq":"IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf"}


def fonts():
    for name, fp in {"Text":"cambria.ttc", "Em":"cambriai.ttf", "Strong":"cambriab.ttf",
                     "StrongEm":"cambriaz.ttf", "Title":"constan.ttf", "TitleI":"constani.ttf",
                     "Sans":"segoeui.ttf", "Bold":"seguisb.ttf", "SansI":"segoeuii.ttf",
                     "BoldI":"seguisbi.ttf", "Mono":"consola.ttf"}.items():
        pdfmetrics.registerFont(TTFont(name, str(FONTS/fp)))
    pdfmetrics.registerFontFamily("Text", normal="Text", bold="Strong", italic="Em", boldItalic="StrongEm")
    pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Bold", italic="SansI", boldItalic="BoldI")


def label(x, y, s, face="Sans", size=10, color=INK, anchor="left"):
    book.setFont(face, size)
    book.setFillColor(color)
    {"left":book.drawString, "right":book.drawRightString, "mid":book.drawCentredString}[anchor](x,y,s)


def line(x,y,x1,y1,color=GRID,width=.6):
    book.setLineWidth(width)
    book.setStrokeColor(color)
    book.line(x,y,x1,y1)


def box(x,y,w,h,color):
    book.setFillColor(color)
    book.rect(x, y, w,h, fill=1,stroke=0)


def reference(match):
    name,url = match.groups()
    if url.startswith("../../inbox/pdf/"):
        file,sep,anchor = url[6:].partition("#")
        url = papers[file] + sep + anchor
    elif url.startswith("../../codebases/"):
        _,_,_,repo,path=url.split("/",4)
        anchor = {"models/llama_kivi.py":"#L125-L174","opt.py":"#L127-L225",
                  "datautils.py":"#L10-L18","quant.py":"#L6-L10"}[path]
        url = f"https://github.com/{repos[repo]}/{path}{anchor}"
    if url.startswith("https://"):
        return f'<a href="{url}" color="#007065"><u>{name}</u></a>'
    return name


def format_inline(s):
    s = html.escape(s,quote=False)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", reference, s)
    s = re.sub(r"\*\*(.+?)\*\*",r'<b>\1</b>',s)
    s = re.sub(r"\*([^*]+?)\*",r'<i>\1</i>',s)
    s = re.sub(r"`([^`]+?)`",r'<font name="Mono" size="10.5">\1</font>',s)
    return s


def para(s,face="Text",size=12.4,lead=None,width=COL,color=INK,align=0):
    p = Paragraph(format_inline(s),ParagraphStyle("p",fontName=face,fontSize=size,leading=lead or size*1.37,
                  textColor=color,alignment=align,splitLongWords=0))
    p.wrap(width,H*2)
    return p


def onpage(p,x,top):
    p.drawOn(book,x,top-p.height)
    return top-p.height


def heading(text, y, size=23, color=INK, width=COL, x=M, face="Title"):
    return onpage(para(text,face,size,1.16*size,width,color),x,y)


def start(key,title,level=0):
    book.bookmarkPage(key)
    book.addOutlineEntry(title,key,level=level,closed=level>0)


def trim(text,face,size,limit):
    while pdfmetrics.stringWidth(text,face,size)>limit and size>7:
        size -= .2
    return size


def running(left,right,foot):
    n = book.getPageNumber()
    label(M,H-33,left,"Bold",9.1,TEAL)
    label(W-M,H-33,right,"Sans",trim(right,"Sans",9.2,284),SLATE,"right")
    line(M,H-43,W-M,H-43)
    line(M,44,W-M,44)
    label(M,25,foot,"Sans",9,SLATE)
    label(W-M,24,str(n),"Bold",11,TEAL,"right")


def cover(n):
    start("cover",TITLE)
    bg = art.HexColor("#f8f5eb")
    box(0,0,W,H,bg)
    label(M, H-63, "L A N G U A G E   M O D E L S      /      C O M P A N I O N","Bold",9.3,TEAL)
    line(M,H-79,W-M,H-79,TEAL,1)
    label(M-2, H-167, "Quantization", "Title",57,INK)
    label(M-1, H-222, "workbook", "Title",50,INK)
    label(M+1, H-267, "From one byte to the cost of a correct answer", "TitleI",18,RUST)
    # Each horizontal interval is the nearest point on a four-level grid.
    x,y=M,145
    for j in range(4):
        yp = y+52*j
        line(x,yp,W-M,yp,art.HexColor("#d2dcd5"),.68)
        label(x,yp+8,format(j,"02b"),"Mono",12,TEAL)
        label(W-M,yp+8,str(j-1).replace("-","−"),"Text",13,INK,"right")
    line(x+57,y-26,x+369,y+182,RUST,1.35)
    for j in range(4):
        xp=x+57+78*j
        yp=y+j*52
        line(xp,yp,xp+78,yp,TEAL,3)
        if j<3:
            line(xp+78,yp,xp+78,yp+52,TEAL,1)
        book.setFillColor(INK)
        book.circle(xp+39,yp,4.5,fill=1,stroke=0)
    line(M,85,W-M,85,TEAL,.8)
    label(M,59,"FIRST DRAFT     /     DECEMBER 2026","Bold",9.5,TEAL)
    label(W-M,59,"16 chapters and a final project","Sans",10,INK,"right")
    book.showPage()


def contents():
    source = (SRC/"README.md").read_text("utf-8")
    parts = {}
    plan = {}
    entries = source.split("\n## Contents\n",1)[1].split("\n## ",1)[0]
    for line0 in entries.strip().splitlines():
        line0 = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", line0)
        if line0.startswith("### "):
            name = line0[4:].strip()
            parts[name] = []
        if line0.startswith("**"):
            n,title,desc = re.match(r"\*\*(\d+)\. (.*?)\*\* (.*)",line0).groups()
            n=int(n)
            parts[name].append(n)
            plan[n]=(name,title,desc)
    return source,parts,plan


def preface(source, n):
    start("preface","A question about one bit")
    running("PREFACE",TITLE,"A question about one bit")
    y=heading("A question about one bit", H-69,29)-12
    for p in source.split("## Contents")[0].strip().split("\n\n")[3:]:
        y=onpage(para(p,size=12.9,lead=17.8),M,y)-9
    y=heading("Using the workbook",y-5,18,TEAL)-7
    for p in [
        "Try the small decisions on paper. When two answers seem plausible, write down what would make you change your mind. Then turn the page. You will get more out of the proof if you have a guess for it to overturn.",
        "Each chapter ends with problems and worked solutions. Run the companion programs with Python 3.10 or newer. The first searches every way of spending a single byte. The final project trains a small language model on the book you are reading.",
        "Most examples use invented numbers small enough to check by hand. Underlined links lead to papers and code. In the last chapter, pay special attention to which numbers came from an experiment and which ones we get to choose.",
        "Select a chapter on the next three pages. Click a running header to return to the contents."]:
        y=onpage(para(p,size=12.4,lead=16.8),M,y)-8
    assert y>40, y
    book.showPage()


def toc(parts, plan, nums):
    start("contents","Contents")
    for k,indices in enumerate(((0,1),(2,),(3,4))):
        running("CONTENTS",TITLE,"Select a chapter title to jump to its first page.")
        y=H-62
        for j in indices:
            key=list(parts)[j]
            y=heading(key,y,21,TEAL)-7
            for i in parts[key]:
                _,title,desc = plan[i]
                label(M,y-12,f"{i:02}","Bold",10.5,RUST)
                label(M+29,y-12,title,"Strong",13.3,INK)
                if i in nums:
                    label(W-M,y-12,str(nums[i]),"Bold",10,TEAL,"right")
                    book.linkRect("",f"c{i}",(M,y-18,W-M,y+3),relative=0,thickness=0)
                y=onpage(para(desc,size=11.2 if k!=1 else 12,lead=14.2 if k!=1 else 16,width=COL-30,color=SLATE),M+29,y-19)-(12 if k!=1 else 17)
            y-=9
        if k==1:
            line(M,y,W-M,y)
            y=heading("Project and reference",y-17,19,TEAL)-11
            for i in (17,18,19):
                label(M,y-12,plan[i][1],"Strong",12.8,INK)
                label(W-M,y-12,str(nums[i]),"Bold",10,TEAL,"right")
                book.linkRect("",f"c{i}",(M,y-16,W-M,y+3),relative=0,thickness=0)
                y-=25
            for name,key in [("Index","index")]:
                label(M,y-12,name,"Strong",12.8,INK)
                label(W-M,y-12,str(nums[key]),"Bold",10,TEAL,"right")
                book.linkRect("",key,(M,y-16,W-M,y+3),relative=0,thickness=0)
                y-=23
        if y<36:
            print(f"Tight contents page {k+1} at {y:.2f}")
        book.showPage()


def readpages(filename):
    src = (SRC/f"{filename}.md").read_text("utf-8")
    src=re.sub(r"<!--.*?-->","",src,flags=re.S).strip()
    title,rest=src.split("\n",1)
    sections=re.split(r"\n(?=## )",rest)
    pages=[title+"\n\n"+sections[0].strip()+"\n\n"+sections[1]]+sections[2:]
    return [[b.strip() for b in re.split(r"\n\s*\n",p.strip()) if b.strip() and
             not re.match(r"\[(Back to|Book plan|Return to)",b)] for p in pages]


def make_table(block,scale):
    rows=[[c.strip() for c in row.strip().strip("|").split("|")] for row in block.splitlines()]
    aligns = [2 if c.endswith(":") else 0 for c in rows.pop(1)]
    count=len(aligns)
    assert all(len(row)==count for row in rows), block
    size=10.45*scale
    def plain(cell):
        return re.sub(r"\*|`","",cell)
    wid=[max(pdfmetrics.stringWidth(plain(row[i]),"Bold" if j==0 else "Sans",size)+19 for j,row in enumerate(rows)) for i in range(count)]
    if sum(wid)<COL:
        wid=[w+(COL-sum(wid))/count for w in wid]
    else:
        base = [min(w,64) for w in wid]
        ratio = (COL-sum(base))/(sum(wid)-sum(base))
        wid=[a+(b-a)*ratio for a,b in zip(base,wid)]
    cooked=[]
    for j,row in enumerate(rows):
        ps=[para(c,"Sans",size,1.27*size,wid[i]-14,TEAL if j==0 else INK,align=aligns[i]) for i,c in enumerate(row)]
        ht=max(p.height for p in ps)+9*scale
        cooked.append((ps,ht))
    def draw(y):
        for j,(ps,ht) in enumerate(cooked):
            if not j:
                box(M,y-ht,COL,ht,MINT)
            x=M
            for p,w in zip(ps,wid):
                onpage(p,x+7,y-(ht-p.height)/2)
                x+=w
            y-=ht
            line(M,y,W-M,y,GRID,.55)
    return sum(row[1] for row in cooked),draw


def layout(blocks,scale):
    out=[]
    for b in blocks:
        before,after=0,8.4
        if b.startswith("|"):
            h,draw=make_table(b,scale)
            before,after=2,11
        elif b.startswith("!["):
            fn = b.split("](")[-1].rstrip(")")
            d = art.FIGURES[fn]()
            h=d.height*scale
            def draw(y,d=d,h=h):
                book.saveState()
                book.translate(M+COL*(1-scale)/2,y-h)
                book.scale(scale,scale)
                renderPDF.draw(d,book,0,0)
                book.restoreState()
            before,after=2,9
        else:
            inset=0
            if b.startswith("# "):
                size=trim(b[2:],"Title",30, COL-3)
                p=para(b[2:],"Title",max(size,24)*scale,width=COL,lead=max(size,24)*scale*1.14)
                after=13
            elif b.startswith("## "):
                size = (17 if out else 23.3)*scale
                before,after=(4,6) if out else (0,13)
                p=para(b[3:],"Title",size,size*1.17,color=TEAL if out else INK)
            elif b.startswith("### "):
                p=para(b[4:],"Bold",13.1*scale,color=TEAL)
                before,after=4,6
            elif b.startswith("> "):
                text=b[2:].strip()
                quote = text.startswith(("“",'"'))
                inset=15 if quote else 0
                size=13.3*scale
                if not quote:
                    size=max(10.2,trim(text.replace("*",""),"Text",size,COL-5))
                p=para(text,"Em" if quote else "Text",size,1.34*size,width=COL-2*inset,color=TEAL,align=0 if quote else 1)
                before,after=3,12
            else:
                p=para(b,size=12.65*scale,lead=17.5*scale)
            h=p.height
            def draw(y,p=p,inset=inset):
                if inset:
                    line(M+2,y,M+2,y-p.height,TEAL,1.7)
                onpage(p,M+inset,y)
        out.append((before*scale,h,after*scale,draw))
    return out


def chapter(i,pages,plan):
    part,title,_ = plan[i]
    assert pages[0][0] == "# "+title, pages[0][0]
    start(f"c{i}",f"{i}. {title}" if i<=16 else title)
    for j,blocks in enumerate(pages):
        if j:
            start(f"c{i}p{j}",blocks[0].strip("# "),1)
        running(f"CHAPTER   {i:02}" if i<=16 else part.upper(),title if j else part,part if j else TITLE)
        maximum=H-65-57
        scale=1.0
        while True:
            lays=layout(blocks,scale)
            used=sum(a+b+c for a,b,c,_ in lays)-lays[-1][2]
            if used<=maximum or scale<=.815:
                break
            scale=round(scale-.015,3)
        if used>maximum:
            raise ValueError(f"Overflow in {i}/{j+1} by {used-maximum:.0f}pt")
        if scale<.90 or used<maximum*.62 or "--verbose" in sys.argv:
            print(f"Page {book.getPageNumber():3} chapter {i:02}.{j+1} space {maximum-used:4.0f} scale {scale:5.3f} {blocks[0][:60]}")
        y=H-65
        gap=min(2.4,(maximum-used)*.26/max(len(lays)-1,1))
        for before,ht,after,draw in lays:
            y-=before
            draw(y)
            y-=ht+after+gap
        book.linkRect("","contents",(M,H-43,W-M,H-16),thickness=0)
        book.showPage()


# Each reference is chapter.section, with one short lesson per printed page.
TOPICS = """
Accuracy 10.5 15.5 17.5
Accumulator 13.7 18.5
Activations 7.1 14.4
AdaRound 5.7 6.7
Affine grid 2.3 18.2
Alignment 11.6 18.6
Allocation, bit budget 10.1 10.4
Asymmetric reconstruction 5.3 5.5
Attention 12.1 12.2
Bandwidth 13.3 13.4
Batch size 13.4 13.5
BF16 16.2 18.3
Bigram model 17.2
Binary16 2.4 17.3 18.3
Blind directions 3.4 3.5 19.6
Block fitting 5.6
BRECQ 5.7
Cache, keys and values 12.1 12.4 12.6
Calibration data 1.5 14.1 14.8
Calibration draws 14.6 15.8
Centering inputs 3.8
Cholesky factorization 4.7 19.4
Clipping 2.1 17.4 18.2
Codebook 9.1 9.2 9.6
Compensation 4.2 4.6 19.2
Correlation 3.2 4.4 9.3
Cost per success 16.1 16.3 16.6
Cross-entropy 6.5 15.2 15.4
Damping 4.7 4.9 19.5
Decoding bits 1.1 11.1 17.3
Decoding tokens 13.5 16.2
Distillation 6.5
Document weighting 14.1 14.2 14.3
Dot product 1.2 8.1 13.2
Dynamic programming 10.4
E2M1 18.4
Equivalent transforms 7.2 7.7 8.4
Fixed overhead 16.4
Floating point 18.3 18.4
FP16 11.2 18.3
GPTQ 4.6 4.7 15.4
Greedy decisions 4.3 10.4
Group size 2.4 11.4 18.6
Hadamard transform 8.3
Held-out data 1.5 14.8 17.1
Hessian 4.7 19.5
Input second moment 3.3 14.3 19.1
Integer dot product 13.2 18.5
Kernel 13.1 13.6
KIVI 12.3 12.5
KV cache 12.1 12.4 12.6
Layer reconstruction 3.3 5.3
Learned rounding 5.7 6.2
Likelihood 15.2
Logarithms 6.5 15.2 17.2
Loss, squared 1.3 2.2 3.3
McNemar test 15.7
Memory traffic 11.6 13.1 13.3
Metadata 2.4 11.4 12.4
Mixed precision 10.2 10.4
Model selection 6.4 14.8 17.6
Nearest rounding 1.1 3.6 18.2
Nullspace 3.5 19.6
Offset 11.5 12.4
Outliers 7.1 7.6
Packing 11.1 17.3
Padding 11.6 18.6
Paired evaluation 15.5 15.6 16.5
Perplexity 15.2 15.3 17.5
Post-training quantization 6.2 17.4
Prediction error 4.4 19.3
Prefill 13.5
Projection 11.4 13.1
QAT 6.2 6.4 6.8
Quantization, vector 9.1 11.5
Quantizer 1.1 18.2
QuaRot 8.7
Reconstruction targets 5.3 5.4
Relative error 14.5
Replay 9.4 9.5 14.4
Residual connection 8.5
RMS normalization 8.7
Roofline model 13.3 13.4
Rotation 8.1 8.4 8.6
Rounding order 4.3 4.6
Scale fitting 2.2 2.3 17.4
Schur complement 19.3
Sensitivity 10.3 10.6
SmoothQuant 7.5 7.6
Softmax 12.2 17.2
Standard error 15.6 15.8
Storage budget 11.4 11.5 17.3
Straight-through estimator 6.3
Subnormal numbers 18.3
Ternary codes 11.2 11.3
Test leakage 14.8
Ties 1.3 6.4 18.2
Tokens 1.2 15.1
Transfer bound 19.6
Two’s complement 18.1
Uniform grid 2.1 18.2
Validation 6.4 14.8 17.6
Vector quantization 9.1 9.3
W4A16 18.6
Windows 14.2 15.1
Zero point 2.3 13.2 18.2
"""


def index_pages(chapters,nums):
    entries = TOPICS.strip().splitlines()
    per = (len(entries)+3)//4
    for n in range(2):
        if n==0:
            start("index","Index")
        running("INDEX",TITLE,"Select a page number to return to the text.")
        heading("Index" if not n else "Index, continued",H-65,23)
        for col in range(2):
            offset = (n*2+col)*per
            x=M+col*(COL/2+10)
            for j,entry in enumerate(entries[offset:offset+per]):
                terms=entry.split()
                topic=" ".join(x for x in terms if not x[0].isdigit())
                refs=[tuple(map(int,v.split("."))) for v in terms if v[0].isdigit()]
                y=H-117-19.5*j
                end=x+COL/2-10
                for ch,sect in reversed(refs):
                    assert 0 < sect <= len(chapters[ch])
                    num = str(nums[ch]+sect-1)
                    label(end,y,num,"Bold",9.3,TEAL,"right")
                    w=pdfmetrics.stringWidth(num,"Bold",9.3)
                    book.linkRect("",f"c{ch}" + (f"p{sect-1}" if sect>1 else ""),
                                  (end-w-2,y-3,end+2,y+11),relative=0,thickness=0)
                    end-=w+7
                label(x,y,topic,"Text",trim(topic,"Text",10.9,end-x),INK)
        book.linkRect("","contents",(M,H-43,W-M,H-16),thickness=0)
        book.showPage()


if __name__=="__main__":
    fonts()
    for fn,draw in art.FIGURES.items():
        art.export_svg(fn,draw())
    source,parts,plan=contents()
    chapters = {}
    nums = {}
    page = 6
    for i,name in enumerate(files,1):
        nums[i]=page
        chapters[i]=readpages(name)
        if i>16:
            plan[i] = (extras[i-17][0],chapters[i][0][0][2:],"")
        page+=len(chapters[i])
    nums["index"]=page
    PDF.parent.mkdir(exist_ok=True,parents=True)
    book=canvas.Canvas(str(PDF),pagesize=(W,H),pageCompression=1,invariant=1)
    book.setTitle(TITLE)
    book.setSubject("From one byte to the cost of a correct answer")
    book.setAuthor(TITLE)
    cover(len(chapters))
    preface(source,len(chapters))
    toc(parts,plan,nums)
    for i,pages in chapters.items():
        chapter(i,pages,plan)
    index_pages(chapters,nums)
    book.save()
    print(f"{book.getPageNumber()-1} pages in {PDF}")
