"""Draw the figures from the small constructed examples in the text."""
from math import sin,cos,pi,sqrt
from pathlib import Path
from html import escape

HERE=Path(__file__).resolve().parent
F=HERE/'figures'
F.mkdir(exist_ok=True)
ink='#142e37'
accent='#00695e'
rust='#af4320'
dim='#425e68'
grid='#c9dad7'
sage='#e3f2ed'
cream='#fbf2e5'

def start(name,h):
    items.clear()
    items.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="640" height="{h}" viewBox="0 0 640 {h}" role="img" aria-label="{escape(name)}"><title>{escape(name)}</title>')

def end(file):
    (F/(file+'.svg')).write_text('\n'.join(items+['</svg>']),encoding='utf-8')

def label(x,y,s,size=15,c=ink,a='start',weight=400):
    items.append(f'<text x="{x}" y="{y}" fill="{c}" text-anchor="{a}" font-size="{size}" font-family="Segoe UI, Arial, sans-serif" font-weight="{weight}">{escape(s)}</text>')

def line(x,y,X,Y,c=grid,w=1,dash='none'):
    items.append(f'<line x1="{x}" y1="{y}" x2="{X}" y2="{Y}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}"/>')

def box(x,y,w,h,c=grid):
    items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

def dot(x,y,c=accent,r=4.6):
    items.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" stroke="white" stroke-width="1.6"/>')

def curve(xy,c=accent,w=2.5,dash='none'):
    pts=' '.join(f'{x:.2f},{y:.2f}' for x,y in xy)
    items.append(f'<polyline fill="none" stroke="{c}" stroke-width="{w}" stroke-linejoin="round" stroke-dasharray="{dash}" points="{pts}"/>')

items=[]
start('The same four candidate weights seen under two error metrics',267)
for x0,title,ro,loss in [(148,'Distance in weight space',0,.37),(476,'Output error on the two tokens',.8,.11368)]:
    label(x0,20,title,16,ink,'middle',600)
    x=lambda v:x0+(v-.5)*139
    y=lambda v:139-(v-.5)*139
    for a in [0,1]:
        line(x(a),y(-.15),x(a),y(1.15))
        line(x(-.15),y(a),x(1.15),y(a))
    path=[]
    for i in range(241):
        th=i*pi/120
        l=sqrt(loss/(1+ro))*cos(th)
        r=sqrt(loss/(1-ro))*sin(th)
        path.append((x(.44+(l+r)/sqrt(2)),y(.42+(l-r)/sqrt(2))))
    curve(path,accent,2.3)
    for a,b in [(0,0),(1,0),(0,1),(1,1)]:
        hilite=(a,b)==(int(ro>0),0)
        col=rust if hilite else ink
        dot(x(a),y(b),col,7 if hilite else 4.2)
        label(x(a)+(-18 if not a else 13),y(b)+5,f'({a}, {b})',14,col,'end' if not a else 'start',600 if hilite else 400)
    dot(x(.44),y(.42),accent,5.6)
    label(x(.44)+10,y(.42)+3,'w',16,accent,'start',600)
    label(x0,256,'Closest  (1, 0)' if ro else 'Closest  (0, 0)',15,rust,'middle',600)
end('01-contours')

start('Which rounded row wins as the two channels become more correlated?',243)
x=lambda v:55+550*(v+.2)/1.2
y=lambda v:188-151*(v+.75)
box(55,y(.288),x(1/7)-55,y(-.74)-y(.288),cream)
box(x(1/7),y(.288),605-x(1/7),y(-.74)-y(.288),sage)
for v in [-.6,-.4,-.2,0,.2]:
    line(55,y(v),605,y(v),dim if v==0 else grid,1.3 if v==0 else 1)
    label(44,y(v)+5,f'{v:.1f}'.replace('-','−'),14,dim,'end')
for v in [-.2,0,.2,.4,.6,.8,1]:
    label(x(v),210,f'{v:.1f}'.replace('-','−'),14,dim,'middle')
label(54,16,'Excess loss of (1, 0) over (0, 0)',15,ink,'start',600)
line(x(-.2),y(.288),x(1),y(-.72),accent,3)
dot(x(1/7),y(0),rust,5)
label(x(1/7)+10,y(0)-12,'Switch at 1/7',14,rust,'start',600)
label(132,140,'(0, 0) wins',15,rust,'middle',600)
label(490,89,'(1, 0) wins',15,accent,'middle',600)
label(330,237,'Input cross moment  ρ',15,ink,'middle')
end('01-correlation')

start('Three attempts to reconstruct the teacher output',236)
for i,(name,values,clr) in enumerate([('Teacher',[2.8,2.6,1.4],ink),('Best continuous fit',[3.2,2.2,1.0],accent),('Best legal row',[3,2,1],rust)]):
    x=16+210*i
    box(x,10,13,13,clr)
    label(x+21,22,name,15,clr,'start',600)
    for j,v in enumerate(values):
        yy=194-44*v
        xx=66+193*j+41*i
        box(xx,yy,31,194-yy,clr)
        label(xx+15.5,yy-7,f'{v:.1f}',14,clr,'middle',600)
line(36,194,609,194,dim)
for i,n in enumerate(['Token A','Token B','Token C']):
    label(122+193*i,219,n,16,ink,'middle')
end('04-reachable')

start('Loss contribution for each component of the paired reconstruction',157)
label(22,19,'Sum of squared output errors over three tokens',16,ink,'start',600)
for i,(desc,total) in enumerate([('Original weights',1.70),('Best legal row',.56),('Continuous fit',.48)]):
    yy=37+30*i
    label(22,yy+15,desc,14,ink)
    box(176,yy,240*.48,20,rust)
    box(176+240*.48,yy,240*(total-.48),20,accent)
    label(185+240*total,yy+15,f'{total:.2f}',14,ink,'start',600)
box(22,135,12,12,rust)
label(40,146,'Unreachable error  0.48',14,rust)
box(285,135,12,12,accent)
label(303,146,'Extra error from the chosen weights',14,accent)
end('04-floor')

start('Choosing the second stored weight after the first is rounded',247)
x=lambda v:54+548*(v-.69)/.48
y=lambda v:201-530*v
for v in [0,.1,.2,.3]:
    line(54,y(v),602,y(v))
    label(44,y(v)+5,f'{v:.1f}',14,dim,'end')
for v in [.7,.75,.8,.85,.9,.95,1,1.05,1.1,1.15]:
    label(x(v),222,f'{v:.2f}',13,dim,'middle')
curve([(x(t),y(4*(t-.93)**2+.0304)) for t in [.69+.48*i/200 for i in range(201)]])
for v,name,c,dx,dy in [(.75,'Restored  0.75',rust,12,-8),(.93,'Fitted  0.93',accent,-10,-40),(1,'Rounded  1.00',ink,11,12)]:
    top=y(4*(v-.93)**2+.0304)
    line(x(v),top,x(v),201,c,1.2,'4 3')
    if v==.93:line(x(v),top,x(v),top-31,accent,1)
    dot(x(v),top,c,6)
    label(x(v)+dx,top+dy,name,15,c,'middle' if v==.93 else 'start',600)
label(54,18,'Output loss with the first weight fixed at 1',16,ink,'start',600)
label(328,244,'Stored value of the second weight',14,dim,'middle')
end('08-restore')

start('Two allocations with an allowance of six MiB',177)
for i,(title,choices) in enumerate([('Greedy',[('A',2,5),('B',3,7),('Unused',1,0)]),('Optimal',[('B',3,7),('C',3,6)])]):
    yy=17+i*60
    label(12,yy+26,title,16,ink,'start',600)
    off=93
    gain=0
    for key,n,g in choices:
        c={'A':rust,'B':accent,'C':ink,'Unused':grid}[key]
        box(off,yy,n*75-2,43,c)
        label(off+n*37.5-1,yy+27,key+('   +'+str(g) if g else ''),15,'white' if g else ink,'middle',600)
        off+=n*75
        gain+=g
    label(580,yy+27,f'+{gain}',19,ink,'middle',600)
for i in range(7):
    line(93+75*i,126,93+75*i,132,dim)
    label(93+75*i,149,str(i),14,dim,'middle')
line(93,126,543,126,dim)
label(316,171,'Extra storage (MiB)',14,dim,'middle')
end('08-budget')

start('Decomposing the output of a routed mixture on one token',211)
label(8,17,'Weighted contributions to one output',15,ink,'start',600)
for j,(n,c) in enumerate([('A',accent),('B',rust),('C',ink)]):
    box(452+j*55,5,12,12,c)
    label(471+j*55,17,n,15,ink)
for i,(n,values) in enumerate([('Original',[3.75,0,0]),('Experts rounded',[3,.75,0]),('Scores changed',[2.4,1.2,0]),('New pair',[2,0,3])]):
    yy=34+40*i
    offset=146
    label(8,yy+20,n,15,ink)
    for v,c in zip(values,[accent,rust,ink]):
        if v:
            box(offset,yy,v*85-1,31,c)
            label(offset+v*42.5,yy+21,f'{v:.2f}',14,'white','middle',600)
            offset+=v*85
    label(offset+9,yy+21,f'{sum(values):.2f}',16,ink,'start',600)
end('12-routing')
