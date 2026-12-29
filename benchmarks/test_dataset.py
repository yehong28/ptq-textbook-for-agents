"""Regression checks through the public streaming interfaces."""
from collections import Counter
from decimal import Decimal
import gzip
import hashlib
import json
import sys
import unittest

from load import BASE, FIELDS, records, load, decimal_score


class Dataset(unittest.TestCase):
    def test_index(self):
        sys.path.insert(0,str(BASE.parent))
        from paper_filters import read_index
        catalog={r["id"] for r in read_index()["papers"]}
        papers={r["paper_id"]:r for r in records(BASE/"papers.jsonl")}
        coverage={r["paper_id"]:r for r in records(BASE/"coverage.jsonl")}
        self.assertEqual(set(papers),catalog)
        self.assertEqual(set(coverage),catalog)
        self.assertEqual({x['key'] for x in records(BASE/'screening.jsonl')},
                         {p['key'] for p in papers.values() if p['text_sha256']})
        for i,c in coverage.items():
            self.assertEqual(c['key'],papers[i]['key'])
            self.assertEqual(bool(c['cells']),c['state']=='partial')
            self.assertEqual(c['cells'],sum(c[k] for k in ('numeric','expression','missing','oom','nonfinite_or_failed')))
            self.assertEqual(bool(c['shard']),bool(c['cells']))

    def test_schema_and_totals(self):
        schema=json.loads((BASE/'schema.json').read_text('utf8'))
        self.assertEqual(schema['required'],FIELDS)
        counts=Counter()
        for r in load():
            self.assertEqual(list(r),FIELDS)
            self.assertIn(r['status'],schema['properties']['status']['enum'])
            self.assertIn(r['direction'],schema['properties']['direction']['enum'])
            self.assertEqual(r['score'] is not None,r['status'] in {'numeric','expression'})
            self.assertEqual(decimal_score(r) is not None,r['status']=='numeric')
            self.assertRegex(r['source_url'],r'^https?://')
            self.assertRegex(r['text_sha256'],'^[0-9a-f]{64}$')
            if r['pdf_sha256']:
                self.assertRegex(r['pdf_sha256'],'^[0-9a-f]{64}$')
            counts[r['paper_id']]+=1
        self.assertEqual(counts,Counter({r['paper_id']:r['cells'] for r in records(BASE/'coverage.jsonl') if r['cells']}))

    def test_repeated_value(self):
        cells=list(load('2210.17323',model='OPT-175B',method='GPTQ',weight_bits='4',benchmark='WikiText2'))
        self.assertEqual({x['locator'] for x in cells},{'Table 3','Table 5'})
        self.assertEqual([decimal_score(r) for r in cells],[Decimal('8.37')]*2)
        self.assertEqual(len({r['id'] for r in cells}),2)
        self.assertEqual(next(load('2210.17323',locator='Table 3',model='OPT-350M',method='full'))['score'],'22.00')

    def test_discrepant_values(self):
        rows=load('2402.10631',method='BitDistiller',model='WizardCoder-7B',benchmark='HumanEval',weight_bits='2')
        self.assertEqual([(r['page'],r['locator'],r['score']) for r in rows],
                         [(7,'Table 2','36.59'),(8,'Table 4','36.58')])

    def test_context_columns(self):
        cells=list(load('P5WG3ugXiS',locator='Table 5'))
        for key,values in [('RULER-16K',['55.1±3.7','54.5','50.0±2.2','55.4±1.1']),
                           ('RULER-32K',['50.0±5.1','48.1','45.8±0.8','51.6±0.1'])]:
            self.assertEqual([r['reported'] for r in cells if r['benchmark']==key],values)
        # The shared baseline spans five comparison columns in the printed table.
        self.assertEqual(len(list(load('2506.12044',method='Full precision'))),4)

    def test_progress(self):
        report=json.loads((BASE/'progress.json').read_text('utf8'))
        manifest=list(records(BASE/'coverage.jsonl'))
        self.assertEqual(report['catalog_entries'],len(manifest))
        self.assertEqual(report['states'],Counter(r['state'] for r in manifest))
        self.assertEqual(report['cells'],sum(r['cells'] for r in manifest))
        self.assertEqual(report['core_method_states'],{'partial':69})
        digest=hashlib.sha256()
        with gzip.open(BASE/'combined.jsonl.gz','rb') as f:
            for chunk in iter(lambda:f.read(1048576),b''):
                digest.update(chunk)
        self.assertEqual(report['combined_jsonl_sha256'],digest.hexdigest())

    def test_visual_transcription(self):
        rows=load('Q285',locator='Table 3',benchmark='PTB')
        self.assertEqual([r['reported'] for r in rows],['83.3','85.3','83.8'])
        self.assertEqual(next(load('Q285',locator='Figure 6(c)',reported='7.3'))['model'],None)

    def test_figure_and_hardware(self):
        vicuna=list(load('2306.00978',locator='Figure 5',method='AWQ',model='Vicuna-7B'))
        self.assertEqual([(r['metric'],r['score']) for r in vicuna],[('wins','23'),('ties','5'),('losses','52')])
        latency=list(load('2210.17323',locator='Table 6',metric='average latency per token',method='GPTQ'))
        self.assertEqual({r['hardware']:r['score'] for r in latency},{'2 × A6000 48GB':'130','1 × A100 80GB':'71'})

    def test_unavailable_and_unknown(self):
        limit=next(load('2502.15779',reported='Inf'))
        self.assertEqual((limit['status'],limit['score'],decimal_score(limit)),('expression','Inf',None))
        self.assertEqual(next(load('HQQ',status='oom'))['score'],None)
        self.assertEqual(next(load('HQQ'))['page'],None)
        self.assertEqual(next(load('5n4xeaG7bM',reported='×'))['status'],'nonfinite_or_failed')
        with self.assertRaises(ValueError):
            list(load('../other'))
        with self.assertRaises(ValueError):
            list(load(typo='foo'))


if __name__=='__main__':
    unittest.main()
