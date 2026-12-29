"""Offline audit of ranges, physical page spans and decimal evidence.
A match is a check on transcription, not proof of correct column or interpretation.
"""
import sys,json,re,unicodedata
from pathlib import Path
from decimal import Decimal
from collections import Counter
from build import D, ROOT, sources, pages, read

sys.path.insert(0,str(ROOT/'ptq/research_notes/review_synthesis'))
from check_proceedings_references import decimals

def main():
    papers=sources()
    warnings=[]
    tests=0
    for k,r in papers.items():
        if not r.get('additional'):continue
        text=(ROOT/r['source']).read_text('utf8')
        s=re.split(r'^---p\. \d+---$',text,flags=re.M)
        assert len(s) in (r['pages']+1,r['pages']+2),(k,r['pages'],len(s))
        for field,ref in [('additional','additional_pages')]:
            src=' '.join(' '.join(s[j] for j in pages(r[ref],r['pages'])).split())
            assert src.strip(),(k,ref)
            src=unicodedata.normalize('NFKC',src.replace('−','-'))
            nums=decimals(src,True)
            vals=decimals(r[field])
            tests+=len(vals)
            unmatched=[v for v in sorted(vals) if v not in nums and v/100 not in nums and v*100 not in nums]
            if unmatched:warnings.append((k,r.get('row',''),r[ref],','.join(map(str,unmatched))))
    print('Decimal checks',tests,'manual checks',len(warnings))
    for w in warnings:print(*w)
    print('Coverage',dict(Counter((r['venue'],r['main']) for r in papers.values())))
if __name__=='__main__':main()
