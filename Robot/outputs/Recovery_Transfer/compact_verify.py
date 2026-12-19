"""Portable audit for the lower-compute experiment.

The integer check is standalone and uses no sklearn or official score modules.
--raw DIR additionally compares every listed action set to simulator results.
--scores repeats the cluster bootstrap in a temporary directory.
--all also refits each reader in a temporary directory without score files.
"""
from collections import Counter,defaultdict
from pathlib import Path
import math,statistics,argparse,sys,os,csv,hashlib,json,shutil,subprocess,tempfile

ROOT=Path(__file__).resolve().parent
def check(name):
    for entry in (ROOT/name).read_text().splitlines():
        d,p=entry.split('  ',1)
        assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==d,p

def audit(raw=None,dry=False):
    plan=json.loads((ROOT/'compact/plan.json').read_text())
    blocks=plan['excluded'][:1] if dry else plan['blocks']
    out=ROOT/('compact/dry' if dry else 'compact/results')
    bykey=json.loads((out/'counts.json').read_text())
    costs=json.loads((out/'cost.json').read_text())
    per=json.loads((out/'blocks.json').read_text())
    arms=[plan['main'],plan['baseline']]+plan['secondary']+plan['descriptive']
    sets=defaultdict(Counter)
    visited=set()
    sums=Counter()
    totals=defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:[0,0])))
    cache=None
    for row in csv.DictReader((out/'paired.csv').open()):
        b=row['block'];g=int(row['scene']);s=int(row['slot'])
        a=set(map(int,row['tried'].split()));y=set(map(int,row['successful'].split()))
        allowed=set(map(int,row['legal'].split()))
        assert 0<=s<3 and len(a)==4 and len(allowed)==9
        assert all(0<=t<15 for t in a|allowed|y)
        assert (b,g,s) not in visited
        visited.add((b,g,s))
        assert not y.intersection(a) if int(row['failed']) else bool(y.intersection(a))
        if raw:
            if cache is None or (b,g)!=cache:
                record=json.loads((raw/b/'private'/f'{g:04}.json').read_text())
                cache=(b,g)
            assert record['i']==g and {j for j,h in enumerate(record['outcomes'][s]) if h}==y
            assert {int(h['a']) for h in record['past'] if h['k']==s}==a
            assert {int(h['a']) for h in record['details'] if h['k']==s and h['success']}==y
        wins={k:int(row[k]) in y for k in arms if k not in ('oracle','cover')}
        for name in ('compact','no_W','no_I','no_A','nearby','plain'):
            assert int(row[name]) in allowed
        for name in ('compact','original'):
            sums[name]+=int(row[name+'_visits'])
        wins.update(oracle=bool(y),cover=bool(y&allowed))
        for group,ok in [('all',True),('failed',not bool(y&a)),('prior',bool(y&a)),
                           ('failed_solvable',not bool(y&a) and bool(y))]:
            if not ok:continue
            for bucket in ('total',b):
                v=sets[bucket,group];v['n']+=1
                for k in arms:
                    v[k,'hits']+=wins[k]
                    v[k,'gains']+=wins['compact'] and not wins[k]
                    v[k,'harms']+=not wins['compact'] and wins[k]
            if group in ('all','failed'):
                vals=totals[group][b][g]
                vals[0]+=int(wins['compact'])-int(wins['original'])
                vals[1]+=1
    assert visited=={(tag,g,s) for tag,n,_ in blocks for g in range(n) for s in range(3)}
    for b,data in [('total',bykey)]+list(per.items()):
        for name,r in data.items():
            v=sets[b,name]
            assert r['n']==v['n']
            for k in arms:
                assert all(v[k,h]==r[k][h] for h in ('hits','gains','harms'))
                assert abs(100*(v['compact','hits']-v[k,'hits'])/v['n']-r[k]['pp'])<1e-6
    for k in sums:assert costs[k]['sum_visits']==sums[k]
    report={'raw':bool(raw),'n':len(visited),'methods_including_oracles':len(arms),'internal_tests':dict(sums)}
    for name in ('all','failed'):
        v=sets['total',name]
        p=(v['compact','hits']-v['original','hits'])/v['n']
        sigma=0.
        for b,n,seed in blocks:
            vals=[totals[name][b][j] for j in range(n)]
            sigma+=n*statistics.variance(z-p*count for z,count in vals)
        se=math.sqrt(sigma)/v['n']
        report[name]={'n':v['n'],'wins':v['compact','hits'],'baseline':v['original','hits'],
            'recover':v['original','gains'],'lost':v['original','harms'],'pp':round(p*100,6),
            'linearized_scene_se_pp':round(100*se,6)}
    return report

def reproduce(scores,all_models):
    plan=json.loads((ROOT/'compact/plan.json').read_text())
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             VECLIB_MAXIMUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    with tempfile.TemporaryDirectory(prefix='hands-compact-') as tmp:
        work=Path(tmp)
        def stage(p):
            (work/p).parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(ROOT/p,work/p)
        def run(*args):
            subprocess.run([sys.executable,'-B',*args],cwd=work,env=env,check=True)
        for p in ['compact/plan.json','data/dev.npz','data/dev_y.npz','memory.py','methods.py',
                  'action_model.py','predict.py','compact_predict.py','compact_policy.py','compact_check.py',
                  'baseline.py','instructions.json']:stage(p)
        for tag,n,seed in plan['blocks']:
            stage(f'data/{tag}.npz');stage(f'compact/predictions/{tag}.npz')
            if all_models:run('compact_check.py',tag)
        stage('compact_score.py')
        for name,n,seed in plan['excluded']+plan['blocks']:
            for suffix in ['.npz','_y.npz']:stage(f'data/{name}'+suffix)
        run('compact_score.py')
        for line in (ROOT/'compact/RESULTS.sha256').read_text().splitlines():
            d,p=line.split('  ',1)
            assert hashlib.sha256((work/p).read_bytes()).hexdigest()==d,p
        print('Compact score files identical to published checksums.')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw',type=Path)
    ap.add_argument('--dry',action='store_true')
    ap.add_argument('--scores',action='store_true')
    ap.add_argument('--all',action='store_true')
    ap.add_argument('--save',type=Path)
    args=ap.parse_args()
    check('compact/LOCK.sha256')
    if not args.dry:
        check('compact/PREDICTIONS.sha256')
        check('compact/RESULTS.sha256')
    ans=json.dumps(audit(args.raw,args.dry),sort_keys=True,indent=2)+'\n'
    print(ans,flush=True)
    if args.save:args.save.write_text(ans)
    if not args.dry and (args.scores or args.all):reproduce(args.scores,args.all)
