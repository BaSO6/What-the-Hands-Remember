import json
import unittest
import csv
import numpy as np

from action_grid import Grid, HERE
from bridge import command_score, link_table


class MockScorer:
    """Uniform full vocabulary at t=0. Logits for b1=31744 increase with t."""
    def directional(self, tokens, *, terminal_ids, layer, kind, direction, h):
        a = int(tokens[0]==31744)
        n = 32064
        def lp(t):
            return a*t - np.log(n+np.expm1(t))-6*np.log(n)+np.log(len(terminal_ids))
        return dict(logp=lp(0),minus=lp(-h),plus=lp(h),score=a-1/n)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.grid = Grid({'assets':{
            'config.json':{'sha256':'f1119b0e0d6c93f10fbd0ad1996c3bff5a7bbb18040d8b2b828c69d302eacd4d'},
            'dataset_statistics.json':{'sha256':'54ca346948d5e62e9519a9ed93e45f0a069b9ec997ad1f48f1d8867d4d2d86d2'}}})
        self.kw = dict(layer=0,kind='V',direction=1,h=1e-4)

    def test_aliases(self):
        _,a = self.grid.decode([31744]+[31870]*5+[31744])
        r = command_score(MockScorer(),self.grid,a,**self.kw)
        self.assertEqual((r['prefixes'],r['last_ids']),(2,65))
        self.assertAlmostEqual(r['logp'],np.log(130)-7*np.log(32064))
        self.assertAlmostEqual(r['score'],.5-1/32064)
        self.assertAlmostEqual(r['score'],r['finite_difference'],places=8)
        a[-1]=1
        r = command_score(MockScorer(),self.grid,a,**self.kw)
        self.assertEqual(r['last_ids'],191)
        a[1]+=.05
        with self.assertRaises(ValueError):
            command_score(MockScorer(),self.grid,a,**self.kw)

    def test_mug_table(self):
        with (HERE/'data/tables.csv').open() as f:
            table, = [t for t in csv.DictReader(f) if t['world'].endswith('26_t06')
                      and (t['bins'],t['i'],t['j']) == ('8','rx','ry')]
        with (HERE/'data/commands.jsonl').open() as f:
            commands = {r['id']:r for r in map(json.loads,f)}
        control = json.loads((HERE/'physics'/(table['world']+'.json')).read_text())
        result = link_table(MockScorer(),self.grid,table,commands,control,**self.kw)
        self.assertEqual(result['analytic']['contrast'][-1],-2.)
        self.assertAlmostEqual(result['analytic']['alpha'],0.)
        self.assertAlmostEqual(np.linalg.norm(result['analytic']['contrast'][:3]),1.0288259848430102e-6)
        with self.assertRaises(ValueError):
            link_table(MockScorer(),self.grid,dict(table,c11=table['c00']),commands,control,**self.kw)


if __name__=='__main__':
    unittest.main()
