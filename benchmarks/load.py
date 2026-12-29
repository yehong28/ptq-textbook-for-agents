"""Portable loader. Scores are strings. Call decimal_score for plain finite numbers only."""
import argparse
from collections import Counter
from decimal import Decimal
import json
import gzip
from pathlib import Path
import re

BASE = Path(__file__).resolve().parent
DIMENSIONS = (
    'method model checkpoint benchmark benchmark_version split shots prompt evaluator '
    'protocol metric direction unit weight_bits activation_bits kv_bits format group_size '
    'calibration training mixed_precision effective_bits hardware notes'
).split()
FIELDS = ('id paper_id version source_url pdf_sha256 text_sha256 page locator panel row column '
          'reported score status').split() + DIMENSIONS
NUMBER = re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?')


def records(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf8') as f:
        for line in f:
            yield json.loads(line)


def decimal_score(record):
    score=record['score']
    if score and NUMBER.fullmatch(score):
        return Decimal(score)
    return None


def load(key=None, **filters):
    """Stream the combined dataset or a single manifest key, with exact field filters."""
    unknown=set(filters)-set(FIELDS)
    if unknown:
        raise ValueError(f'Unknown fields {sorted(unknown)}')
    if key is None:
        source=BASE/'combined.jsonl.gz'
    else:
        if not re.fullmatch(r'[A-Za-z0-9._-]+',key):
            raise ValueError('Use a manifest key, not a path')
        source=BASE/'shards'/(key+'.jsonl')
    for record in records(source):
        if all(record[k]==v for k,v in filters.items()):
            yield record


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--key',help='one source key from coverage.jsonl')
    parser.add_argument('--where',action='append',default=[],metavar='FIELD=VALUE')
    parser.add_argument('--limit',type=int,default=5)
    args=parser.parse_args()
    filters=dict(x.split('=',1) for x in args.where)
    counts=Counter()
    for i,record in enumerate(load(args.key,**filters)):
        if i<args.limit:
            print(json.dumps(record,ensure_ascii=False))
        counts[record['status']]+=1
    print('Cells',sum(counts.values()),dict(counts))
