"""Rebuild the primary-source inventory from the research workspace, separately from the portable dataset."""
from pathlib import Path
import csv, json, hashlib, re, sys, collections

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE.parent))
from paper_filters import read_index

def digest(b):
    return hashlib.sha256(b).hexdigest()

def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def textpages(text):
    split = re.split(r'(?m)^(?:---p\. \d+---|--- PDF page \d+ ---|=== PAGE \d+ ===)\s*$',text)
    if len(split)>1:
        return split[1:]
    return text.rstrip('\n\r\f ').split('\f')

def scan():
    ps=read_index()['papers']
    conference=ROOT/'data/quant_conferences'
    tmp=ROOT/'tmp'
    extra=tmp/'combined'
    arxiv=tmp/'bench-input'
    links=[json.loads(line) for line in (conference/'manifest.jsonl').read_text('utf8').splitlines()]
    links.extend(json.loads((extra/'extra.json').read_text('utf8')))
    links.extend(json.loads((extra/'further.json').read_text('utf8')))
    assert len(links)==573
    conf={f"Q{x['id']:03d}":x for x in links}
    iclr={x['forum_id']:x for x in csv_rows(next((tmp/'ptq_papers').glob('*.csv')))}
    pdfs={p.stem.split('v')[0]:p for p in (tmp/'core-repos').rglob('*.pdf') if re.fullmatch(r'\d{4}\.\d+(?:v\d+)?',p.stem)}
    for x in csv_rows(ROOT/'ptq/literature_index.csv'):
        f=ROOT/'ptq'/x['pdf_file']
        if f.is_file():
            pdfs[x['paper_id'].split(':')[-1]]=f
    for p in sorted(ps,key=lambda p:p['id']):
        i=p['id']
        u=p['url']
        t=f=None
        version=pdfhash=archive=archive_revision=identity=None
        key=i
        status='missing'
        if i in conf:
            x=conf[i]
            assert x['id'] in (82,322,519) or x['title']==p['title']
            home=conference if x['id']<469 else extra
            t,f=home/(i[1:]+'.txt'),home/(i[1:]+'.pdf')
            pdfhash=digest(f.read_bytes())
            assert not x.get('sha256') or pdfhash==x['sha256'],i
            u=x.get('pdf_url') or p['url']
            version=f"{p['venue']} {p['year']} proceedings"
            status='proceedings'
            identity='proceedings ID' if x['id'] in (82,322,519) else 'proceedings ID and title'
        elif i in iclr:
            x=iclr[i]
            u=x['pdf_url'] or 'https://openreview.net/pdf?id='+i
            if x['status']=='ok':
                t=tmp/'ptq_papers'/(i+'.txt')
                pdfhash=x['pdf_sha256'] or None
                archive=x['source_url']
                archive_revision=x['revision'] or None
                identity=x['title_check'] or x['match_basis']
                status=x['source_type']
                if 'arXiv' in status:
                    stamp=re.search(r'/pdf/(\d{4}\.\d+v\d+)(?:\.pdf)?$',u)
                    version=stamp[1] if stamp else (x['arxiv_id'] or x['revision'])
                if x['text_sha256'] and digest(t.read_bytes())!=x['text_sha256']:
                    identity+=' (local text hash changed)'
        elif re.match(r'https://arxiv.org/abs/\d{4}\.\d+',u):
            key=u.split('/')[-1].split('v')[0]
            u=u.replace('/abs/','/pdf/')
        elif 'dropbox.tech/' in u:
            key='HQQ'
            if (arxiv/'HQQ.html').exists():
                t=arxiv/'HQQ.html'
                status='author web article'
                identity='catalog URL and title'
        elif 'LyCORIS' in u:
            key='LyCORIS'
            u=u.split('#')[0]
        else:
            key='ref-'+digest(i.encode())[:12]
            status='collection link'
        if t is None and status=='missing':
            f=pdfs.get(key,arxiv/(key+'.pdf'))
            if f.is_file():
                import pymupdf
                t=arxiv/(key+'.txt')
                pdfhash=digest(f.read_bytes())
                if not t.is_file() or t.stat().st_mtime < max(f.stat().st_mtime,Path(__file__).stat().st_mtime):
                    with pymupdf.open(f) as doc:
                        # Embedded fonts can encode a glyph as a literal form feed.
                        s='\f'.join(page.get_text().replace('\f',' ') for page in doc)
                    t.write_text(s,encoding='utf8',newline='\n')
                s=t.read_text('utf8')
                stamp=re.search(r'arXiv:\s*('+re.escape(key)+r'v\d+)',s)
                if stamp:
                    version=stamp[1]
                    u='https://arxiv.org/pdf/'+version
                status='arXiv PDF' if 'arxiv.org' in u else 'publisher PDF'
                identity='version stamp' if stamp else 'catalog file or URL'
        body=t.read_bytes() if t else None
        pages=textpages(body.decode('utf-8-sig')) if body else []
        yield dict(paper_id=i,key=key,title=p['title'],venue=p['venue'] or None,year=p['year'] or None,
            catalog_url=p['url'],source_url=u,version=version,source_status=status,identity=identity,
            pdf_sha256=pdfhash,text_sha256=digest(body) if body else None,archive_url=archive,
            archive_revision=archive_revision,pages=None if key=='HQQ' else len(pages) or None),t,pages

def main():
    inventory=[]
    paths={}
    candidates=[]
    for row,path,pages in scan():
        key=row['key']
        if path:
            paths[key]=str(path.relative_to(ROOT).as_posix())
        inventory.append(row)
        end=None
        locations=[]
        for number,page in enumerate(pages,1):
            boundary=re.search(r'(?im)^[ \t]*(?:[0-9.]+[ \t]+)?(?:r *e *f *e *r *e *n *c *e *s|bibliography|appendix(?: [a-z])?)[ \t]*\r?$',page)
            if boundary:
                page=page[:boundary.start()]
                end=number
            for m in re.finditer(r'(?im)^[ \t]*(Table|Figure|Fig\.)[ \t]+([0-9]{1,3})[ \t]*[:.]',page):
                locations.append([number,m[1].lower(),m[2]])
            if boundary:
                break
        if pages:
            candidates.append(dict(key=key,boundary_page=end,caption_candidates=locations))
    assert len({x['key'].lower() for x in inventory})==len(inventory)
    for name,records in [('papers',inventory),('screening',candidates)]:
        (HERE/(name+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in records),encoding='utf8',newline='\n')
    (ROOT/'tmp/bench-input/paths.json').write_text(json.dumps(paths,ensure_ascii=False,indent=1),encoding='utf8')
    print(len(inventory),collections.Counter(r['source_status'] for r in inventory))
    print('changed text hashes',sum('changed' in (r['identity'] or '') for r in inventory))
    print(len(candidates),'sources screened',sum(len(x['caption_candidates']) for x in candidates),'caption candidates')

if __name__=='__main__':
    main()
