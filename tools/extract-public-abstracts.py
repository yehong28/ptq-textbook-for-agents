"""Select public OpenReview abstract metadata from the existing pinned local cache.
No raw paper bodies, figures, reviews or profiles are read/exported. The archive
revision is identified; the exact revision of the original OpenReview note is unknown.
"""
from pathlib import Path
import json,gzip,re,hashlib,unicodedata,collections,argparse
ROOT=Path(__file__).resolve().parent.parent

def normalize(t):return re.sub(r'[^\w]','',unicodedata.normalize('NFKC',t).casefold())

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,required=True);p.add_argument('--abstract-index',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    manifest=json.loads((a.cache/'manifest.json').read_text('utf8'))
    catalog=json.loads(re.search(r'<script id="paper-data" type="application/json">(.*?)</script>',(ROOT/'paper-index.html').read_text('utf8'),re.S)[1]); source=json.loads(a.abstract_index.read_text('utf8'))
    allowed={p['id']:p for p in catalog['papers'] if p['id'] in source and any(r.get('forum_id')==p['id'] for r in p['tables'].get('ICLR metadata',[]))}
    rows={}; rejected=collections.Counter(); years=collections.Counter();blocked=set()
    for snap in manifest:
        raw=gzip.decompress((a.cache/snap['cache_file']).read_bytes())
        assert hashlib.sha256(raw).hexdigest()==snap['sha256'] and len(raw)==snap['uncompressed_bytes']
        records=json.loads(raw);assert len(records)==snap['record_count']
        for rec in records:
            k=rec['id']
            if k not in allowed or k in blocked:continue
            paper=allowed[k]; t=rec.get('abstract'); forum='https://openreview.net/forum?id='+k
            if rec.get('site')!=forum or not paper['url'].startswith('https://openreview.net/') or k not in paper['url']:rejected['forum-link']+=1;continue
            if normalize(rec['title'])!=normalize(paper['title']) or normalize(source[k]['title'])!=normalize(paper['title']):rejected['title mismatch']+=1;continue
            if not isinstance(t,str) or not t.strip() or t!=source[k]['abstract']:rejected['empty/disagrees cache']+=1;continue
            row={'paper_id':k,'title':rec['title'],'abstract':t,'source_url':forum,'metadata_source_url':snap['url'],'snapshot_year':snap['year'],'snapshot_revision':snap['revision'],'snapshot_sha256':snap['sha256'],'note_revision':None,'rights':'OpenReview article metadata CC0 (to extent rights owned)','rights_url':'https://openreview.net/legal/terms'}
            if k in rows and rows[k]!=row:rejected['duplicate conflicting snapshot']+=1;rows.pop(k,None);blocked.add(k);continue
            rows[k]=row;years[snap['year']]+=1
    a.out.write_text(''.join(json.dumps(v,ensure_ascii=False,separators=(',',':'))+'\n' for k,v in sorted(rows.items())),encoding='utf8',newline='\n')
    print(json.dumps({'records':len(rows),'catalog_matches':len(allowed),'rejected':dict(rejected),'years':dict(years)}))
if __name__=='__main__':main()