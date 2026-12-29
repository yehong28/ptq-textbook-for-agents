"""Vector illustrations shared by the Markdown edition and the print edition."""

from pathlib import Path
from reportlab.graphics import renderSVG
from reportlab.graphics.shapes import Drawing, Line, Rect, String, Circle, PolyLine
from reportlab.lib.colors import HexColor

HERE = Path(__file__).resolve().parent
INK = HexColor("#122f35")
TEAL = HexColor("#007065")
RUST = HexColor("#aa401e")
SLATE = HexColor("#435e62")
MINT = HexColor("#e6f4ef")
SAND = HexColor("#fbeddf")
GRID = HexColor("#cbdad6")
PAPER = HexColor("#ffffff")
WIDTH = 426
FIGURES = {}


def figure(name):
    def register(draw):
        FIGURES[name + ".svg"] = draw
        return draw
    return register


def label(d, x, y, s, color=INK, size=10, anchor="middle", face="Sans"):
    d.add(String(x, y, str(s), fontName=face, fontSize=size, fillColor=color, textAnchor=anchor))


def line(d, x1, y1, x2, y2, color=GRID, w=.7, dashed=False):
    d.add(Line(x1, y1, x2, y2, strokeWidth=w, strokeColor=color,
               strokeDashArray=[3, 3] if dashed else None))


def dot(d, x, y, color, r=3):
    d.add(Circle(x, y, r, strokeColor=None, fillColor=color))


def panel(d, x, y, w, h, color):
    d.add(Rect(x, y, w, h, fillColor=color, strokeColor=None))


@figure("bytes")
def bytes_figure():
    d = Drawing(WIDTH, 89)
    for i, name in enumerate(("A","B")):
        c = (TEAL, RUST)[i]
        codes = (0, 1-i, 1, 3)
        y = 50 - 35*i
        label(d, 6, y+3, name, c, 14, face="Bold")
        for j, n in enumerate(codes):
            x = 33 + j*52
            panel(d, x, y-4, 46, 28, (MINT if not i else SAND) if j==1 else HexColor("#f1f4f3"))
            label(d, x+23, y+5, f"{n:02b}", c if j==1 else INK, 15, face="Mono")
            label(d, 296+j*39, y+5, str(n-1).replace("-","−"), c if j==1 else INK, 14, face="Bold")
        line(d, 249,y+10,271,y+10,SLATE,1)
        line(d, 266,y+14,271,y+10,SLATE,1)
        line(d, 266,y+6,271,y+10,SLATE,1)
    return d


@figure("mixture")
def mixture():
    d = Drawing(WIDTH, 158)
    X = lambda p: 41 + 351*p
    Y = lambda cost: 31 + 138*cost
    for cost in (0,.3,.6):
        line(d, 41,Y(cost),392,Y(cost))
        label(d, 33, Y(cost)-3.5, f"{cost:.1f}", SLATE, 9.5, "end")
    label(d, 41,144,"Mean squared output error", SLATE,10,"start","Bold")
    for n in (0,2,4,6,7,8,10):
        label(d, X(n/10),17,str(n),INK if n==7 else SLATE,10,face="Bold" if n==7 else "Sans")
    label(d,216,2,"Copies of v among ten inputs",SLATE,10)
    for name, f, color in (("A", lambda p: .0225+.4*p, TEAL), ("B",lambda p: .7225-.6*p,RUST)):
        line(d,X(0),Y(f(0)),X(1),Y(f(1)),color,2.1, name=="B")
        for n in (0, 6, 8, 10):
            dot(d,X(n/10),Y(f(n/10)),color,2.6)
        label(d,X(1)+12,Y(f(1))-4,name,color,11,face="Bold")
    line(d,X(.7),Y(0),X(.7),Y(.3025),SLATE,.7,True)
    dot(d,X(.7),Y(.3025),INK,3.7)
    label(d,X(.7),Y(.3025)+28,"Tie at 0.3025",INK,10.2,face="Bold")
    return d


@figure("packing")
def packing():
    d = Drawing(WIDTH, 82)
    for j,n in enumerate((2,2,1,0)):
        x=116+j*85
        panel(d,x-32,38,64,25,SAND if j==3 else MINT)
        label(d,x,46,f"{n:02b}",RUST if j==3 else TEAL,14,face="Mono")
        label(d,x,20,str(4-j),INK,11,face="Bold")
        label(d,x,3,str(n-1).replace("-","−"),SLATE,11)
    for y,s in [(47,"Bits"),(20,"Position"),(3,"Symbol")]:
        label(d,0,y,s,SLATE,10,"start","Bold")
    line(d,370,74,116,74,RUST,1.1)
    line(d,116,74,122,78,RUST,1.1)
    line(d,116,74,122,70,RUST,1.1)
    return d


@figure("cache-window")
def windows():
    d = Drawing(WIDTH, 119)
    for x,col,txt in [(111,RUST,"Full precision"),(275,TEAL,"Compressed")]:
        panel(d,x,104,10,9,col)
        label(d,x+15,104,txt,SLATE,9.5,"start","Bold")
    for j,(left,name) in enumerate(((73,"Keys"),(261,"Values"))):
        label(d,left,82,name,INK,10,"start","Bold")
        for r,n in enumerate((31,32,33)):
            y=58-r*25
            if j==0:
                label(d,0,y+1,f"{n} tokens",SLATE,9.5,"start")
            for i in range(33):
                compressed = i < (n//32*32 if j==0 else max(n-32,0))
                xp=left+i*4.9
                panel(d,xp,y,4.1,12,GRID if i>=n else TEAL if compressed else RUST)
                if i>=n:
                    panel(d,xp+.7,y+.7,2.7,10.6,PAPER)
                if compressed:
                    panel(d,xp,y+5.6,4.1,.8,PAPER)
    return d


@figure("roofline")
def roofline():
    d = Drawing(WIDTH,177)
    X = lambda m: 32 + m*.925
    Y = lambda t: 32 + t*9
    for t in (0,4,8,12):
        line(d,32,Y(t),X(320),Y(t))
        label(d,25,Y(t)-3,t,SLATE,9.5,"end")
    for n in (0,64,128,192,256,320):
        label(d,X(n),18,n,SLATE,9.5)
    label(d,32,162,"Time per batch (µs)",INK,10,"start","Bold")
    label(d,180,1,"Token rows in this batch",SLATE,10)
    for idx,(name,base,slope,col) in enumerate([("Original traffic",8.388608,.01024,INK),
            ("Packed traffic",2.228224,.01024,TEAL),("Arithmetic",0,.04194304,RUST)]):
        line(d,X(0),Y(base),X(320),Y(base+320*slope),col,1.9,idx==2)
        label(d,X(320)+8,Y(base+320*slope)-3,name,col,10,"start","Bold")
        if idx<2:
            m=base/(.04194304-slope)
            yy=Y(.04194304*m)
            line(d,X(m),Y(0),X(m),yy,SLATE,.65,True)
            dot(d,X(m),yy,INK,3)
            label(d,X(m)-8,yy+11,round(m,2),INK,10,"end","Bold")
    return d


@figure("thresholds")
def thresholds():
    d = Drawing(WIDTH, 136)
    X = lambda s: 43 + (s-1.4)*900
    Y = lambda r: 70 + (r-1)*302
    t=5114/3330
    panel(d,X(t),Y(.84),X(t*89/84)-X(t),Y(1.17)-Y(.84),SAND)
    for r in (.90,1,1.1):
        line(d,X(1.4),Y(r),X(1.8),Y(r),SLATE if r==1 else GRID)
        label(d,33,Y(r)-3,f"{r:.1f}",SLATE,9.5,"end")
    for s in (1.4,1.5,1.6,1.7,1.8):
        label(d,X(s),9,f"{s:.1f}×",SLATE,9.5)
    label(d,2,125,"Time relative to the original",SLATE,10,"start","Bold")
    label(d,424,125,"Generation speed multiplier →",SLATE,10,"end","Bold")
    for h,c in [(t,TEAL),(t*89/84,RUST)]:
        pts=[]
        for j in range(41):
            x=1.4+j/100
            pts.extend((X(x),Y(h/x)))
        d.add(PolyLine(pts,strokeColor=c,strokeWidth=1.8,strokeDashArray=[4,2] if c==RUST else None))
        dot(d,X(h),Y(1),c,3.25)
    label(d,X(1.66),Y(1.015),"Per success",RUST,10,"start","Bold")
    label(d,X(1.536)-5,Y(.941),"Per attempt",TEAL,10,"end","Bold")
    return d


@figure("fit")
def scale_fit():
    d=Drawing(WIDTH,120)
    X=lambda s: 43+700*(s-1)
    Y=lambda loss: 27+81*(loss-.2)
    pts=[]
    for h in (.25,.5,1):
        line(d,X(1),Y(h),X(1.5),Y(h))
        label(d,X(1)-8,Y(h)-3,h,SLATE,9.5,"end")
    for j in range(101):
        s=1+j/200
        pts += [X(s),Y(12*(s-1.25)**2+.25)]
    d.add(PolyLine(pts,strokeColor=TEAL,strokeWidth=1.9))
    for v,s,cost,color in [(1,"1",1,SLATE),(1.25,"5/4",.25,TEAL),(4/3,"4/3",1/3,RUST),(1.5,"1.5",1,SLATE)]:
        line(d,X(v),21,X(v),Y(cost),color,.6,True)
        dot(d,X(v),Y(cost),color,3.3)
        label(d,X(v),7,s,color,10,face="Bold")
    label(d,43,106,"Total squared error",SLATE,10,"start","Bold")
    label(d,423,7,"Step",SLATE,10,"end")
    label(d,213,59,"Minimum",TEAL,10,face="Bold")
    return d


@figure("blind")
def blind():
    d=Drawing(WIDTH,125)
    line(d,24,63,400,63,GRID)
    line(d,121,3,121,123)
    line(d,63,5,178,120,TEAL,1.7)
    line(d,167,110,167,15,SLATE,.7,True)
    for y,legend,c in [(109,"(1, 1)     Both inputs land here",TEAL),(17,"(1, −1)   A different test",RUST)]:
        dot(d,167,y,c,4)
        label(d,185,y-4,legend,c,10.5,"start","Bold")
    label(d,402,68,"Position 2",SLATE,9.5,"end")
    label(d,109,112,"Position 4",SLATE,9.5,"end")
    label(d,82,36,"Equal",TEAL,9.5,"end")
    label(d,82,24,"inputs",TEAL,9.5,"end")
    return d


@figure("repair")
def balance():
    d=Drawing(WIDTH,113)
    X=lambda v: 43+(v+.02)*390
    line(d,17,33,409,33,SLATE)
    for j in range(9):
        dot(d,X(.86),38+6*j,TEAL,2.55)
    dot(d,X(-.02),38,TEAL,2.65)
    label(d,X(-.02),51,"One",TEAL,10,face="Bold")
    label(d,X(.86),98,"Nine",TEAL,10,face="Bold")
    for t in (-.02,.86):
        label(d,X(t),15,str(t).replace("-","−"),SLATE,10)
    line(d,X(.772),30,X(.772),62,RUST,1.2)
    label(d,X(.772)-6,53,"Mean 0.772",RUST,10,"end","Bold")
    return d


@figure("reach")
def reach():
    d=Drawing(WIDTH,102)
    X=lambda n: 99+34*n
    panel(d,X(4)-11,19,22,66,SAND)
    label(d,X(4),91,"Target",RUST,10,face="Bold")
    for i in range(10):
        label(d,X(i),6,i,SLATE,9.8)
    for a,y in [(2,68),(3,34)]:
        label(d,0,y-3,f"Start at {a}",INK,10,"start","Bold")
        line(d,X(0),y,X(9),y)
        for j in range(4):
            dot(d,X(a*j),y,RUST if a*j==4 else TEAL,4.2)
    return d


@figure("staircase")
def staircase():
    d=Drawing(WIDTH,132)
    X=lambda x: 43+114*x
    Y=lambda y: 27+27*y
    for n in range(4):
        line(d,43,Y(n),X(3),Y(n))
        label(d,33,Y(n)-3,n,SLATE,9.5,"end")
        x1,x2=X(max(0,n-.5)),X(min(3,n+.5))
        line(d,x1,Y(n),x2,Y(n),TEAL,2)
        for end in (x1,x2):
            hollow = n%2 and end!=X(3)
            d.add(Circle(end,Y(n),2.7,strokeColor=TEAL,strokeWidth=1,fillColor=PAPER if hollow else TEAL))
    for x in [0,.5,1,1.5,2,2.5,3]:
        label(d,X(x),10,x,SLATE,9)
    line(d,X(1.3),Y(1),X(1.49),Y(1),RUST,3.3)
    label(d,43,118,"Prediction",SLATE,10,"start","Bold")
    label(d,390,37,"Working weight",SLATE,9.6,"end")
    label(d,X(1.26),Y(1)+11,"1.30 to 1.49",RUST,9.5,"end","Bold")
    return d


@figure("outlier")
def outlier():
    d=Drawing(WIDTH,96)
    X=lambda x: 88+x*34
    line(d,X(1),12,X(1),82,RUST,.95,True)
    for k,y in [(3,71),(1.5,28)]:
        label(d,0,y-4,f"Step {k}",SLATE,10,"start","Bold")
        line(d,X(0),y,X(9),y)
        for j in range(4):
            color=RUST if j==round(1/k) else TEAL
            dot(d,X(j*k),y,color,3.4)
            label(d,X(j*k),y-16,f"{j*k:g}",color,9.5)
        dot(d,X(1),y,RUST,2)
    label(d,X(1),86,"Input 1",RUST,9.5,face="Bold")
    return d


@figure("rotation")
def rotation():
    from math import atan2, sin, cos
    d=Drawing(WIDTH,154)
    x,y,u=105,15,14
    for side,c in [(9,GRID),(6.6,TEAL)]:
        d.add(Rect(x,y,u*side,u*side,strokeWidth=.8,strokeDashArray=[2.4,2.4],strokeColor=c,fillColor=None))
    line(d,94,y,320,y,SLATE)
    line(d,x,5,x,151,SLATE)
    for a,b,c in [(9,1,RUST),(6.6,6.2,TEAL)]:
        ex,ey=x+u*a,y+u*b
        line(d,x,y,ex,ey,c,1.8)
        angle=atan2(b,a)
        for ang in (angle+.45,angle-.45):
            line(d,ex,ey,ex-7*cos(ang),ey-7*sin(ang),c,1.65)
        label(d,ex+10,ey+2,f"({a}, {b})",c,10.5,"start","Bold")
    label(d,95,y+u*9-3,"9",SLATE,10,"end")
    label(d,95,y+u*6.6-3,"6.6",TEAL,10,"end")
    return d


@figure("codebook")
def codebook():
    d=Drawing(WIDTH,134)
    for j,cx in enumerate((102,315)):
        y,u=56,14.5
        label(d,cx,120,("Separate coordinates","One code for both")[j],SLATE,10,face="Bold")
        line(d,cx-55,y,cx+55,y)
        line(d,cx,y-54,cx,y+54)
        pts=[(-2,-2),(-2,2),(2,-2),(2,2)] if not j else [(-3,-3),(-1,-1),(1,1),(3,3)]
        win=(2,2) if not j else (1,1)
        line(d,cx+u*.5,y+u,cx+u*win[0],y+u*win[1],RUST,1.3)
        for a,b in pts:
            dot(d,cx+u*a,y+u*b,TEAL,3)
        dot(d,cx+u*.5,y+u,RUST,2.6)
        label(d,cx+14,y+u-11,"(0.5, 1)",RUST,9.5,"start")
        label(d,cx+u*win[0]+7,y+u*win[1]-2,str(win),TEAL,9.5,"start")
    return d


@figure("overlap")
def overlap():
    d=Drawing(WIDTH,100)
    for m in range(12):
        label(d,63+27*m,83,m+1,SLATE,9.3)
    for i,keys in enumerate(("AAAAA-------","---BBBBBBB--","------CCCCCC")):
        y=66-i*24
        label(d,34,y-3,"ABC"[i],INK,10,"end","Bold")
        for j,s in enumerate(keys):
            x=63+27*j
            panel(d,x-10.5,y-8,21,16, GRID if s=="-" else (TEAL,INK,RUST)[i])
            if s!="-":
                label(d,x,y-3.25,s,PAPER,9.2,face="Bold")
    return d


@figure("switch")
def switch():
    from calibration import saved_pairs
    d=Drawing(WIDTH,98)
    X=lambda p: 30 + (p-.25)*2450
    line(d,30,25,399,25)
    label(d,29,82,"Share of topic A at which each pair ties",SLATE,10,"start","Bold")
    for x in [25,30,35,40]:
        line(d,X(x/100),24,X(x/100),69,GRID,.7,True)
        label(d,X(x/100),8,f"{x}%",SLATE,9.5)
    last=-10
    for t in sorted((b-d0)/(c-a+b-d0) for a,b,c,d0 in saved_pairs):
        y=40 if X(t)-last>10 else 51
        dot(d,X(t),y,TEAL if t>.3 else RUST,3.7)
        last=X(t)
    label(d,X(.3)+9,61,"30%",INK,10,"start","Bold")
    return d


@figure("context")
def context():
    d=Drawing(WIDTH,85)
    tokens="The town clock struck thirteen and every train stopped".split()
    for y,positions,name in [(56,{1,2,3,5,6,7},"Blocks"),(29,set(range(1,9)),"Sliding")]:
        label(d,0,y-3,name,SLATE,9.4,"start","Bold")
        xp=52
        for i,t in enumerate(tokens):
            width=[29,36,36,39,47,30,38,33,48][i]
            color=(RUST if i==4 else TEAL) if i in positions else SLATE
            if i in positions:
                panel(d,xp,y-10,width-1.5,20,SAND if i==4 else MINT)
            label(d,xp+width/2-1,y-3,t,color,9.2)
            xp+=width
    label(d,52,1,"Shaded words are scored.",SLATE,9.1,"start")
    return d


@figure("letters")
def letters():
    d=Drawing(WIDTH,125)
    Y=lambda v: 26+(v-6.8)*75
    for value in (7,7.5,8):
        line(d,39,Y(value),389,Y(value))
        label(d,31,Y(value)-3,f"{value:.1f}",SLATE,9.5,"end")
    xs=(59,207,354)
    for i,title in enumerate(("Original","Fixed rule","Fitted rule")):
        label(d,xs[i],7,title,SLATE,9.5,face="Bold")
    for series,color,name in [([7.39453125]*3,TEAL,"h"),([7.11328125,7.880859375,7.013671875],RUST,"Space")]:
        for i in range(2):
            line(d,xs[i],Y(series[i]),xs[i+1],Y(series[i+1]),color,1.7,name=="Space")
        for x,v in zip(xs,series):
            dot(d,x,Y(v),color,3.1)
        label(d,xs[-1]+10,Y(series[-1])-3,name,color,10,"start","Bold")
    return d


def export_svg(name, drawing):
    """Use portable font stacks in the text version of each drawing."""
    markup = renderSVG.drawToString(drawing)
    if isinstance(markup,bytes):
        markup = markup.decode("utf-8")
    for font, css in (("Bold","Segoe UI, Arial, sans-serif; font-weight: 600"),
                      ("Sans","Segoe UI, Arial, sans-serif"),("Mono","Consolas, monospace")):
        markup = markup.replace("font-family: "+font+";", "font-family: "+css+";")
    (HERE/name).write_text(markup, encoding="utf-8")
