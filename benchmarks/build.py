"""Expand source transcriptions into per-paper and combined JSONL. Check by default."""
import argparse
from collections import Counter
import csv
import hashlib
import gzip
import json
import re
import runpy
from load import BASE, FIELDS, DIMENSIONS, load, records, decimal_score


def encode(item):
    return (json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(',',':'))+'\n').encode()


def classify(value):
    if value=="\\":
        return 'missing'
    if value is None or value.strip().lower() in {'','-','–','—','−','n/a','na','n.a.','/','n.r.','--','…'}:
        return 'missing'
    if value.strip().lower() in {'oom','o.o.m.','out of memory'}:
        return 'oom'
    if value.strip().lower() in {'nan','dvg','dnc','inf','-inf','∞','×','explode','✗','div†','fail','failed','diverge','div.'}:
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
                if status=='expression':
                    assert not v.startswith(("'",'"')) and not v.endswith(("'",'"')),(key,locator,v)
                    assert re.search(r'\d',v) or v in {'✓','False','censored [censored, censored]'},(key,locator,v)
                if v=='False' and 'unsupported hardware' in (d.get('notes') or ''):
                    status='missing'
                if v and v.lower()=='inf' and 'Inf means >100' in (d.get('notes') or ''):
                    status='expression'
                if v and v.lower()=='n.a.' and 'diverg' in (d.get('notes') or '').lower():
                    status='nonfinite_or_failed'
                if v=='–' and 'A dash indicates divergent inference' in (d.get('notes') or ''):
                    status='nonfinite_or_failed'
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


def validate_pages(meta,rows,paths,visual):
    from scan import ROOT,textpages
    key=meta['key']
    body=(ROOT/paths[key]).read_bytes()
    assert hashlib.sha256(body).hexdigest()==meta['text_sha256'],key
    pages=textpages(body.decode('utf-8-sig'))
    numbers=[set(re.findall(r'(?<![\d.])(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?(?!\d|\.\d)',p)) for p in pages]
    exceptions=[]
    for r in rows:
        if (key,r['page'],r['locator']) in visual:
            continue
        if r['score'] is None:
            continue
        page=(r['page'] or 1)-1
        if r['status']=='numeric':
            token=r['score'].lstrip('-+')
            if token in numbers[page] or (token.endswith('.') and token in pages[page]):
                continue
            # The mean and its smaller, subscript SD sometimes touch in PDF text.
            sd=re.search(r'Standard deviation (\d+\.\d+)',r['notes'] or '')
            if sd and token+sd[1] in pages[page]:
                continue
            # Fused subscripts in the Monte Carlo simulations. Check each error
            # against the correct coverage or shortfall column.
            mc=re.search(r'Monte Carlo standard errors from subscripts, coverage (\d+\.\d+), shortfall (\d+\.\d+)',r['notes'] or '')
            if mc and r['column'] in (1,2) and token+mc[r['column']] in pages[page]:
                continue
            # Superscripted accuracy loss can immediately follow the printed score.
            loss=re.search(r'Reported loss (\d+\.\d+%↓)',r['notes'] or '')
            if loss and token+loss[1] in pages[page]:
                continue
            exceptions.append((r['locator'],r['page'],r['reported']))
            continue
        # Remove thousands separators only. A comma can separate interval endpoints.
        expression=re.sub(r'(?<=\d),(?=\d{3}(?!\d))','',r['score']) if '[' not in r['score'] else r['score']
        for value in re.findall(r'\d+(?:\.\d+)?',expression):
            if value in numbers[page] or value in pages[page].replace(',',''):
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
    inspections={}
    for path in sorted((BASE/'reviewed').glob('*.json')):
        part=json.loads(path.read_text('utf-8-sig'))
        assert not set(inspections).intersection(part)
        assert set(part)<=keys and all(isinstance(v,str) and v for v in part.values())
        inspections.update(part)
    if write:
        (BASE/'shards').mkdir(exist_ok=True)
    if check_source:
        paths=json.loads((BASE.parents[1]/'tmp/bench-input/paths.json').read_text('utf8'))
    visual=set()
    for item in json.loads((BASE/'visual-checks.json').read_text('utf8')):
        key=item['key']
        meta=next(r for r in papers if r['key']==key)
        assert meta['pdf_sha256']==item['pdf_sha256']
        script=(BASE/'sources'/(key+'.py')).read_text('utf8')
        assert hashlib.sha256(script.encode()).hexdigest()==item['script_sha256']
        visual.add((key,item['page'],item['locator']))
    manifest=[]
    combined=bytearray()
    summary=Counter()
    populated=Counter()
    panels=set()
    for meta in papers:
        key=meta['key']
        rows,note=parse(meta) if key in sources else ([],None)
        if rows:
            assert meta['text_sha256'] and meta['source_url']
            populated.update(k for r in rows for k in DIMENSIONS if r[k] is not None)
            if check_source:
                validate_pages(meta,rows,paths,visual)
            payload=b''.join(map(encode,rows))
            write_or_check(BASE/'shards'/(key+'.jsonl'),payload,write)
            combined.extend(payload)
            panels.update((key,r['page'],r['locator']) for r in rows)
        counts=Counter(r['status'] for r in rows)
        summary.update(counts)
        if key in inspections and not rows:
            note=inspections[key]
        state=('partial' if rows else 'inspected' if note else 'screened' if meta['text_sha256'] else
               'reference' if meta['source_status'] in ('web reference','collection link') else 'missing')
        manifest.append(dict(key=key,paper_id=meta['paper_id'],title=meta['title'],
            source_url=meta['source_url'],source_status=meta['source_status'],state=state,
            cells=len(rows),numeric=counts['numeric'],expression=counts['expression'],
            missing=counts['missing'],oom=counts['oom'],
            nonfinite_or_failed=counts['nonfinite_or_failed'],
            locators=list(dict.fromkeys((f"p. {r['page']} " if r['page'] else '')+r['locator'] for r in rows)),
            coverage=note,shard='shards/'+key+'.jsonl' if rows else None))
    assert visual<=panels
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
    with (BASE.parent/'ptq/repository-walkthroughs/core/catalog.tsv').open(encoding='utf8') as fp:
        entries=[r for r in csv.DictReader(fp,delimiter='\t') if r['category']=='method']
    core={r['paper_id']:r for r in entries}
    assert len(core)==len(entries) and core.keys()<={r['paper_id'] for r in manifest}
    crosswalk=[]
    for source in manifest:
        pid=source['paper_id']
        if pid not in core:
            continue
        item=core[pid]
        assert (BASE.parent/item['source']).is_file()
        crosswalk.append(dict(paper_id=pid,key=source['key'],title=item['title'],
            walkthrough=item['source'],chapters=item['chapters'].split(','),
            evidence=item['evidence'],state=source['state'],shard=source['shard'],
            cells=source['cells'],numeric=source['numeric']))
    write_or_check(BASE/'core.jsonl',b''.join(map(encode,crosswalk)),write)
    by_source={}
    for entry in manifest:
        by_source.setdefault(entry['source_status'],Counter())[entry['state']]+=1
    report=dict(catalog_entries=len(manifest),states=states,
                identified_texts=sum(bool(p['text_sha256']) for p in papers),
                core_method_states=Counter(r['state'] for r in manifest if r['paper_id'] in core),
                core_cells=sum(r['cells'] for r in crosswalk),
                core_numeric=sum(r['numeric'] for r in crosswalk),
                states_by_source=by_source,
                missing_source_keys=[r['key'] for r in manifest if r['state']=='missing'],
                cells=len(ids),cell_statuses=summary,
                cells_with_non_null_metadata=populated,
                distinct_paper_page_locators=len(panels),visual_locators=len(visual),
                combined_jsonl_bytes=len(combined),
                combined_jsonl_sha256=hashlib.sha256(combined).hexdigest())
    write_or_check(BASE/'progress.json',(json.dumps(report,indent=2,sort_keys=True)+'\n').encode(),write)
    print(len(manifest),'catalog entries',dict(states))
    print(len(ids),'cells',dict(summary),len(panels),'distinct paper/page/locator combinations')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    parser.add_argument('--check-source',action='store_true',help='Requires external private research cache')
    args=parser.parse_args()
    build(args.write,args.check_source)
