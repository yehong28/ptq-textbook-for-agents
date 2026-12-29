"""Verify every paragraph and navigation target, then publish the bookmarked PDF."""
from pathlib import Path
import json,re,sys,unicodedata,shutil,csv

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'tmp/pdfdeps'))
import pymupdf as fitz

def key(t):
    return re.sub(r'[^a-z0-9]', '',unicodedata.normalize('NFKD',t).lower())

def check(pdf,m,toc):
    assert len(pdf)==len(m)+1
    expected=[p-1 for level,_,p in toc if level==2]
    assert [x['page'] for x in pdf[0].get_links()]==expected
    errors=[];blocks=0;external=0
    for n,r in enumerate(m,1):
        page=pdf[n]
        links=page.get_links()
        assert any(u.get('page')==0 for u in links),r['id']
        assert any('#page=' in u.get('uri','') for u in links),r['id']
        external+=sum('uri' in x for x in links)
        t=key(page.get_text())
        for x in r['blocks']:
            blocks+=1
            if key(x) not in t: errors.append((n,r['id'],x[:90]))
        for b in page.get_text('blocks'):
            if b[0]<0 or b[1]<0 or b[2]>page.rect.width+.1 or b[3]>page.rect.height+.1:
                errors.append((n,'outside page',b[:4]))
    print(len(pdf),'pages,',blocks,'verified titles and paragraphs,',external,'source links')
    assert not errors,errors[:10]

def main(preview=False):
    d=ROOT/'tmp'
    manifest=json.loads((d/'conference-print.json').read_text('utf8'))
    toc,m=manifest['toc'],manifest['manifest']
    if not preview:assert (len(m),len(toc))==(469,505)
    if not preview: assert {x['id'] for x in m}=={f'paper-Q{i:03d}' for i in range(469)}
    output=d/'book-proof.pdf' if preview else ROOT/'output/pdf/main-conference.pdf'
    with fitz.open(d/'conference-print.pdf') as pdf:
        check(pdf,m,toc)
        pdf.set_toc(toc,collapse=2)
        pdf.set_metadata({'title':'Quantization of language models · Conference papers',
                          'subject':'Manuscript studies and interpretations · ICML and NeurIPS'})
        pdf.save(output,garbage=3,deflate=True)
    with fitz.open(output) as pdf:
        assert len(pdf.get_toc())==len(toc)
        check(pdf,m,toc)
        for i,n in enumerate([0,1,next(n for n,r in enumerate(m,1) if r['id']=='paper-Q000'),
                              next(n for n,r in enumerate(m,1) if r['id']=='paper-Q461'),len(m)]):
            pdf[n].get_pixmap(matrix=fitz.Matrix(1.2,1.2)).save(d/f'paper-proof-{i}.png')
    if not preview:
        with Path(__file__).with_name('coverage.csv').open(encoding='utf-8-sig') as stream:
            rows=list(csv.DictReader(stream))
        assert [(int(x['print_page']),x['forum_id']) for x in rows]==[(i,x['id'][6:]) for i,x in enumerate(m,2)]
        shutil.copyfile(output,output.with_name('accepted-papers.pdf'))
    print('Wrote',output)

if __name__=='__main__':main('--preview' in sys.argv)
