"""Recover figure estimates from the local PDF drawing paths with PyMuPDF.

Run this file with Python 3.10+ and PyMuPDF installed. Tick positions and series
identities below were checked visually against these specific archived versions.
Point coordinates in the PDF increase downward. All outputs are estimates.
"""
import csv
from collections import defaultdict
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
PDF = HERE.parents[1] / 'inbox' / 'pdf'
rows = []


def paths(name, page):
    with pymupdf.open(PDF / f'{name}.pdf') as doc:
        return doc[page - 1].get_drawings()


def vertices(path):
    seg = path['items']
    assert all(k[0] == 'l' for k in seg)
    return [seg[0][1]] + [k[2] for k in seg]


def emit(source, fig, model, series, x_label, x, metric, value, status='PDF path estimate'):
    rows.append([source, fig, model, series, x_label, x, metric, value, status])


def baq():
    # Figure 1 has four data polylines per panel. Match the order to each legend.
    sizes = ['125M', '350M', '1.3B', '2.7B', '6.7B', '13B', '30B']
    curves = [d for d in paths('BAQ', 7) if d['type'] == 's' and len(d['items']) == 6]
    assert len(curves) == 8
    for i, d in enumerate(curves):
        ppl = i < 4
        names = ['GPTQ-2', 'BAQ-2', 'GPTQ-3', 'RTN-16'] if ppl else ['RTN-16', 'GPTQ-3', 'BAQ-2', 'GPTQ-2']
        assert (d['rect'].x0 < 300) == ppl
        for size, (_, y) in zip(sizes, vertices(d), strict=True):
            value = 10 ** (1 + (374.3095-y)/24.1195) if ppl else 25 + (375.6951-y)*5/9.9373
            emit('BAQ-p007', '1a' if ppl else '1b', 'OPT-'+size, names[i%4], 'size', size,
                 'WikiText2 PPL' if ppl else 'ARC-Easy percent', round(value, 2))
    # The bar heights use a common origin, with a 50M increment per tick.
    bars = [d['rect'] for d in paths('BAQ', 8) if d['fill'] and d['fill'][2]-d['fill'][0] > 0.4]
    assert len(bars) == 9
    counts = [r.height*50_000_000/18.5281 for r in sorted(bars, key=lambda r:r.x0)]
    for bits, val in enumerate(counts):
        emit('BAQ-p008', '2', 'OPT-2.7B', 'BAQ-2', 'bits', bits, 'count', float(f'{val:.3g}'))
    print('BAQ bar total, modal share and weighted mean', round(sum(counts)),
          round(counts[2]/sum(counts), 3), round(sum(i*n for i,n in enumerate(counts))/sum(counts), 4))


def amq():
    # Upper and lower vertices at each x share the same horizontal coordinate.
    bands = [d for d in paths('AMQ', 8) if d['type']=='fs' and d['rect'].x0>355
             and d['rect'].y1<310 and 14<=len(d['items'])<=20 and d['fill_opacity']<0.25]
    assert len(bands) == 4
    for iteration, d in zip([10, 20, 50, 200], sorted(bands, key=lambda d:len(d['items'])), strict=True):
        by_bits = defaultdict(list)
        for x,y in vertices(d):
            by_bits[round(3+(x-405.0151)/68.3528, 1)].append(y)
        widths = {}
        for bits,ys in by_bits.items():
            assert len(set(ys)) == 2
            widths[bits] = round((max(ys)-min(ys))/17.7161, 3)
            emit('AMQ-p008', '11', 'Llama 2 7B', f'iteration {iteration}', 'bits', bits,
                 'C4 PPL band height', widths[bits])
        print('AMQ iteration, width and bits at widest band', iteration, max(widths.values()), max(widths,key=widths.get))


def smoothrot():
    dlist = [d for d in paths('SmoothRot',3) if d['color'] and max(d['color'])-min(d['color'])>0.2
             and d['rect'].x0>340 and d['rect'].y0>370 and d['rect'].width>25]
    assert len(dlist)==6
    for i, model in enumerate(['Llama 2 7B','Llama 3.1 8B','Mistral V3 7B']):
        line, base = dlist[i*2:i*2+2]
        assert base['rect'].height == 0 and line['color'] == base['color']
        beat = []
        for x,y in vertices(line):
            alpha=round(0.2+(x-367.3147)/251.6755,2)
            if y<412.6964:  # Clipped curve endpoint outside the y limits.
                continue
            gap = (base['rect'].y0-y)/20.7044
            emit('SmoothRot-p003','3',model,'SmoothRot minus QuaRot','alpha',alpha,'WikiText-2 PPL difference',round(gap,3))
            if gap<0:
                beat.append(alpha)
        print(model, 'lower PPL than QuaRot at',beat)


def qpalette():
    symbols = defaultdict(dict)
    for d in paths('Q-Palette',6):
        r=d['rect']
        if d['items'][0][0]!='c' or r.width>2 or r.height>2:
            continue
        x,y=(r.x0+r.x1)/2, (r.y0+r.y1)/2
        if 445<x<494 and 455<y<493:  # legend
            continue
        red, green, blue = d['color']
        series='TCQ-ALL' if red>0.5 else ('VQ-2,3,4' if green>0.5 else 'TCQ-2,3,4')
        bits=round(3+(x-423.23746)/93.6203,3)
        score=round(6+(546.82159-y)/41.20169,3)
        symbols[series][bits]=score
        emit('Q-Palette-p006','3','Llama 3.1 8B',series,'bits',bits,'WikiText-2 PPL',score)
    assert sorted(map(len,symbols.values())) == [10,12,12]
    for b,v in sorted(symbols['TCQ-ALL'].items()):
        assert v<symbols['TCQ-2,3,4'][b]<symbols['VQ-2,3,4'].get(b,float('inf'))
        print('Q-Palette',b, v,symbols['TCQ-2,3,4'][b], symbols['VQ-2,3,4'].get(b))


def llmfp4():
    # Rectangle height BEFORE clipping to the displayed MSE range [0, 250].
    bars = sorted([d['rect'] for d in paths('LLM-FP4',13)
                   if d['fill'] and 4.5<d['rect'].width<4.8 and abs(d['rect'].y1-411.0285)<0.01], key=lambda r:r.x0)
    assert len(bars)==45
    for i,r in enumerate(bars):
        layer=[1,5,12][i//15]
        module=['attention','intermediate','output'][(i//5)%3]
        fmt=['INT8','E2M5','E3M4','E4M3','E5M2'][i%5]
        mse=round(r.height*250/(411.0285-327.6253),1)
        status='PDF path estimate' if mse<=250 else 'Unclipped rectangle estimate above visible axis'
        emit('LLM-FP4-p013','4',f'BERT layer {layer}',fmt,'module',module,'MSE',mse,status)
        if mse>250:
            print('BERT hidden portion',layer,module,fmt,mse)


def aqlm():
    curves = [d for d in paths('AQLM',15) if d['rect'].y1<281 and len(d['items'])>50]
    for series,d in zip(['Random','Residual K-means'],sorted(curves,key=lambda d:d['rect'].y0),strict=True):
        pts=vertices(d)
        for step in [250,500,1000,1500,1996]:
            x=84.1352+step*53.573/250
            for (x1,y1),(x2,y2) in zip(pts,pts[1:]):
                if x1 <= x <= x2 + .001 and x2>x1:
                    y=y1+(y2-y1)*(x-x1)/(x2-x1)
                    mse=float(f'{10**((124.1734-y)/46.66043):.3g}')
                    emit('AQLM-p015','4','Llama 2 70B block 10 q_proj',series,'plot step',step,'MSE',mse,'Interpolated PDF path estimate')
                    print('AQLM',series,step,mse)
                    break
            else:
                raise ValueError('Plot step outside path')


if __name__=='__main__':
    for extract in (baq, amq, smoothrot, qpalette, llmfp4, aqlm):
        extract()
    with (HERE/'plot_estimates.csv').open('w',encoding='utf-8',newline='') as out:
        w=csv.writer(out)
        w.writerow(['evidence_note','figure','model','series','x_axis','x','metric','estimate','evidence_type'])
        w.writerows(rows)
    print(len(rows),'estimated values')
