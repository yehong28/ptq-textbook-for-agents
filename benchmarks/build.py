"""Expand source transcriptions into per-paper and combined JSONL. Check by default."""
import argparse
from collections import Counter
import hashlib
import gzip
import json
import re
import runpy
from load import BASE, FIELDS, DIMENSIONS, load, records, decimal_score


def encode(item):
    return (json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(',',':'))+'\n').encode()


def classify(value):
    if value is None or value.strip().lower() in {'','-','–','—','−','n/a','na','n.a.','/','n.r.','--','…'}:
        return 'missing'
    if value.strip().lower() in {'oom','o.o.m.','out of memory'}:
        return 'oom'
    if value.strip().lower() in {'nan','dvg','inf','-inf','∞','×'}:
        return 'nonfinite_or_failed'
    if value.strip().lower()=='n/a∗':
        return 'missing'
    if decimal_score({'score':value}) is not None:
        return 'numeric'
    return 'expression'


def parse(meta):
    key=meta['key']
    out=[]
    report=[]
    panel=0
    def table(page,locator,columns,rows,**shared):
        nonlocal panel
        panel+=1
        assert (page is None and meta['source_status']=='author web article') or (
            type(page) is int and 1<=page<=meta['pages']),(key,page,meta['pages'])
        assert type(locator) is str and locator.strip() and columns and rows
        for i,(info,tokens) in enumerate(rows,1):
            scores=tokens.split() if isinstance(tokens,str) else tokens
            assert len(scores)==len(columns),(key,locator,panel,i,len(scores),len(columns))
            for j,(col,v) in enumerate(zip(columns,scores),1):
                d={**shared,**col,**info}
                assert not set(d)-set(DIMENSIONS),(key,set(d)-set(DIMENSIONS))
                assert {'method','model','benchmark','metric'}<=set(d),(key,locator,d)
                assert d.get('direction') in {None,'higher','lower'}
                assert all(x is None or isinstance(x,str) for x in [*d.values(),v]),(key,d,v)
                status=classify(v)
                record=dict(id=f'{key}/{panel}/{i}/{j}',**{k:meta[k] for k in
                    ('paper_id','version','source_url','pdf_sha256','text_sha256')},
                    page=page,locator=locator,panel=panel,row=i,column=j,reported=v,
                    score=v if status in ('numeric','expression') else None,status=status,
                    **{k:d.get(k) for k in DIMENSIONS})
                assert list(record)==FIELDS
                out.append(record)
    path=BASE/'sources'/(key+'.py')
    if path.exists():
        runpy.run_path(str(path),dict(table=table,coverage=report.append))
        assert len(report)==1 and report[0] and out,key
    return out,report[0] if report else None


def write_or_check(path,payload,write):
    if write and (not path.exists() or path.read_bytes()!=payload):
        path.write_bytes(payload)
    assert path.read_bytes()==payload, f'Stale {path}'


def validate_pages(meta,rows,paths):
    from scan import ROOT,textpages
    key=meta['key']
    body=(ROOT/paths[key]).read_bytes()
    assert hashlib.sha256(body).hexdigest()==meta['text_sha256'],key
    pages=textpages(body.decode('utf-8-sig'))
    numbers=[set(re.findall(r'\d+(?:\.\d+)?',p.replace('−','-').replace(',',''))) for p in pages]
    exceptions=[]
    for r in rows:
        if r['score'] is None:
            continue
        page=(r['page'] or 1)-1
        for value in re.findall(r'\d+(?:\.\d+)?',r['score'].replace(',','')):
            if value in numbers[page] or value in pages[page]:
                continue
            exceptions.append((r['locator'],r['page'],r['reported']))
            break
    if exceptions:
        raise ValueError((key,len(exceptions),exceptions[:12]))


def build(write=False,check_source=False):
    papers=list(records(BASE/'papers.jsonl'))
    keys={p['key'] for p in papers}
    assert len(keys)==len(papers)==len({p['paper_id'] for p in papers})
    sources={f.stem for f in (BASE/'sources').glob('*.py')}
    assert sources<=keys,sources-keys
    if write:
        (BASE/'shards').mkdir(exist_ok=True)
    if check_source:
        paths=json.loads((BASE.parents[1]/'tmp/bench-input/paths.json').read_text('utf8'))
    manifest=[]
    combined=bytearray()
    summary=Counter()
    panels=set()
    for meta in papers:
        key=meta['key']
        rows,note=parse(meta) if key in sources else ([],None)
        if rows:
            assert meta['text_sha256'] and meta['source_url']
            if check_source:
                validate_pages(meta,rows,paths)
            payload=b''.join(map(encode,rows))
            write_or_check(BASE/'shards'/(key+'.jsonl'),payload,write)
            combined.extend(payload)
            panels.update((key,r['locator'],r['page']) for r in rows)
        counts=Counter(r['status'] for r in rows)
        summary.update(counts)
        state=('partial' if rows else 'screened' if meta['text_sha256'] else
               'reference' if meta['source_status'] in ('web reference','collection link') else 'missing')
        manifest.append(dict(key=key,paper_id=meta['paper_id'],title=meta['title'],
            source_url=meta['source_url'],source_status=meta['source_status'],state=state,
            cells=len(rows),numeric=counts['numeric'],expression=counts['expression'],
            missing=counts['missing'],oom=counts['oom'],
            nonfinite_or_failed=counts['nonfinite_or_failed'],
            locators=list(dict.fromkeys((f"p. {r['page']} " if r['page'] else '')+r['locator'] for r in rows)),
            coverage=note,shard='shards/'+key+'.jsonl' if rows else None))
    write_or_check(BASE/'coverage.jsonl',b''.join(map(encode,manifest)),write)
    archive=BASE/'combined.jsonl.gz'
    if write:
        archive.write_bytes(gzip.compress(combined,compresslevel=6,mtime=0))
    with gzip.open(archive,'rb') as stream:
        assert stream.read()==combined
    assert sources=={f.stem for f in (BASE/'shards').glob('*.jsonl')}
    combined_rows=load()
    ids=set()
    for source in manifest:
        if source['shard']:
            for r in load(source['key']):
                assert r==next(combined_rows) and r['id'] not in ids and r['paper_id']==source['paper_id']
                ids.add(r['id'])
    assert next(combined_rows,None) is None
    states=Counter(r['state'] for r in manifest)
    print(len(manifest),'catalog entries',dict(states))
    print(len(ids),'cells',dict(summary),len(panels),'distinct paper/page/locator combinations')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    parser.add_argument('--check-source',action='store_true',help='Requires external private research cache')
    args=parser.parse_args()
    build(args.write,args.check_source)
