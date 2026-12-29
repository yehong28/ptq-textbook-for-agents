"""Build an offline, lazy-loaded, single-file explorer from the committed dataset."""
import argparse,base64,collections,gzip,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
FIELDS=['id','paper_id','version','source_url','page','locator','panel','row','column','reported','score','status','method','checkpoint','benchmark','benchmark_version','split','shots','prompt','evaluator','protocol','metric','direction','unit','weight_bits','activation_bits','kv_bits','format','group_size','calibration','training','mixed_precision','effective_bits','hardware','notes']
def compact(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();groups=collections.defaultdict(list);counts=collections.Counter();papers=set()
    with gzip.open(ROOT/'benchmarks/combined.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            r=json.loads(line);groups[r['model']].append([r[k] for k in FIELDS]);counts[r['status']]+=1;papers.add(r['paper_id'])
    catalog={}
    for line in (ROOT/'benchmarks/papers.jsonl').read_text('utf8').splitlines():
        r=json.loads(line);k=r['paper_id']
        if k in papers:catalog[k]={x:r.get(x) for x in ('title','venue','year','source_status','source_url','catalog_url')}
    for line in (ROOT/'benchmarks/coverage.jsonl').read_text('utf8').splitlines():
        r=json.loads(line);k=r['paper_id']
        if k in catalog:catalog[k].update({x:r.get(x) for x in ('state','cells','coverage')})
    for line in (ROOT/'benchmarks/core.jsonl').read_text('utf8').splitlines():
        r=json.loads(line);k=r['paper_id']
        if k in catalog:catalog[k]['walkthrough']=r.get('walkthrough')
    models=[];chunks=[]
    for model,rows in sorted(groups.items(),key=lambda kv:(-len(kv[1]),kv[0] or '')):
        raw=compact(rows).encode('utf8');packed=gzip.compress(raw,compresslevel=6,mtime=0)
        # Check a round trip for every single lazy-loading shard.
        assert json.loads(gzip.decompress(packed))==rows
        models.append([model,len(rows)]);chunks.append(base64.b64encode(packed).decode('ascii'))
    meta={'fields':FIELDS,'models':models,'chunks':chunks,'papers':catalog,'counts':dict(counts),'cell_count':sum(counts.values()),'paper_count':len(papers)}
    template=(ROOT/'tools/benchmark-explorer.html.in').read_text('utf8'); assert template.count('__PAYLOAD__')==1
    text=template.replace('__PAYLOAD__',compact(meta).replace('<','\\u003c'))
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(text,encoding='utf8',newline='\n')
    print(compact({'cells':sum(counts.values()),'papers':len(papers),'models':len(models),'statuses':dict(counts),'bytes':a.out.stat().st_size}))
if __name__=='__main__':main()