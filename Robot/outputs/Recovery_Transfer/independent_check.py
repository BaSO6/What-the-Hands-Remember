"""Independent audit of archived per-query decisions and terminal measurements.

Pure-Python integer scoring from printed rows. No imports from the official policy
or evaluator. With --raw use the simulator files, not the compact outcome matrices.
"""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,csv,hashlib,json,math,statistics

def manifest(root,name):
    for line in (root/name).read_text().splitlines():
        want,f=line.split('  ',1)
        assert hashlib.sha256((root/f).read_bytes()).hexdigest()==want,f

def one(root,raw,dry=False):
    plan=json.loads((root/'plan.json').read_text())
    blocks=plan['excluded'][:1] if dry else plan['blocks']
    base=root/('dry_check' if dry else 'results')
    t=json.loads((base/'counts.json').read_text())
    r=json.loads((base/'by_block.json').read_text())
    f=json.loads((base/'mechanism.json').read_text())
    aggregate=defaultdict(Counter)
    scenes=defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:[0,0])))
    visited=set()
    outcomes={}
    for row in csv.DictReader((base/'paired.csv').open()):
        i,k=int(row['scene']),int(row['slot'])
        key=(row['block'],i,k)
        assert key not in visited
        visited.add(key)
        methods={'W1I1A1':'new','original':'base','W0I1A1':'no_W','W1I0A1':'no_I','W1I1A0':'no_A','flat200':'flat200'}
        acts={m:int(row[col]) for m,col in methods.items()}
        tried=list(map(int,row['tried'].split()))
        good=set(map(int,row['successful'].split()))
        assert len(tried)==len(set(tried))==4 and 0 in tried
        assert all(0<=a<15 for a in tried+list(good)+list(acts.values()))
        if raw:
            fixture=key[:2]
            if fixture not in outcomes:
                p=raw/row['block']/'private'/('%04d.json'%i)
                d=json.loads(p.read_text())
                assert d['seed']==next(b[2] for b in blocks if b[0]==row['block']) and i==d['i']
                outcomes[fixture]=(d['past'],d['outcomes'])
            past,y=outcomes[fixture]
            assert tried==[w['a'] for w in past if w['k']==k]
            assert good=={u for u,win in enumerate(y[k]) if win}
        o=acts['original'];a=acts['W1I1A1']
        old=o in good;new=a in good
        assert int(row['base_win'])==old and int(row['new_win'])==new
        failed=not set(tried).intersection(good)
        assert int(row['all_failed'])==failed
        change_pos=5*(o//5)+(a%5)
        change_grip=5*(a//5)+(o%5)
        dx=((change_pos in good)-old+new-(change_grip in good))*.5
        dg=((change_grip in good)-old+new-(change_pos in good))*.5
        assert dx==float(row['position_effect']) and dg==float(row['profile_effect'])
        assert dx+dg==new-old
        for subset in ['all','failed' if failed else 'prior']:
            for b in ['pooled',row['block']]:
                cnt=aggregate[b,subset]
                cnt['n']+=1
                cnt['oracle']+=bool(good)
                # The frozen breakdown counts only transitions. Effects can cancel on ties.
                if old!=new:
                    cnt['dx']+=dx
                    cnt['dg']+=dg
                else:
                    cnt['ties_dx']+=dx
                    cnt['ties_dg']+=dg
                for tag,u in acts.items():
                    cnt[tag]+=u in good
                    cnt[tag+'_new']+=new and u not in good
                    cnt[tag+'_loss']+=not new and u in good
            q=scenes[subset][row['block']][i]
            q[0]+=new-old
            q[1]+=1
    assert visited=={(b,i,k) for b,n,_ in blocks for i in range(n) for k in range(3)}
    out=dict(queries=len(visited),raw_checked=bool(raw),scenes=sum(u[1] for u in blocks),checks={})
    for (b,subset),c in aggregate.items():
        dst=(t if b=='pooled' else r[b])[subset]
        assert dst['n']==c['n'] and dst['oracle']['success']==c['oracle']
        for tag in methods:
            assert c[tag]==dst[tag]['success']
            assert c[tag+'_new']==dst[tag]['main_rescues']
            assert c[tag+'_loss']==dst[tag]['main_harms']
        if b!='pooled':continue
        assert c['ties_dx']+c['ties_dg']==0
        assert c['dx']==f[subset]['gain_position']-f[subset]['harm_position']
        assert c['dg']==f[subset]['gain_profile']-f[subset]['harm_profile']
        p=(c['W1I1A1']-c['original'])/c['n']
        ss=0.
        # Ratio influence-function check. Include zero-subgroup scenes. Separate
        # across the two independent cohorts, just as in the formal bootstrap.
        for name,n,_ in blocks:
            residuals=[g-p*k for g,k in [scenes[subset][name][j] for j in range(n)]]
            ss+=n*statistics.variance(residuals)
        se=math.sqrt(ss)/c['n']
        out['checks'][subset]=dict(n=c['n'],orig=c['original'],new=c['W1I1A1'],oracle=c['oracle'],
          gains=c['original_new'],harms=c['original_loss'],pp=round(100*p,6),
          paired_scene_se_pp=round(100*se,6),
          linearized_ci95_pp=[round(100*(p+q*se),6) for q in [-1.959963984540054,1.959963984540054]])
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--dry',action='store_true');ap.add_argument('--raw',type=Path)
    args=ap.parse_args()
    root=Path('.')
    manifest(root,'FREEZE.sha256')
    if not args.dry:
        manifest(root,'PREDICTIONS.sha256')
        manifest(root,'RESULTS.sha256')
    results=one(root,args.raw,args.dry)
    print(json.dumps(results,indent=2))
    if not args.dry:
        Path('validation').mkdir(exist_ok=True)
        target='raw_recount.json' if args.raw else 'csv_recount.json'
        (Path('validation')/target).write_text(json.dumps(results,indent=2)+'\n')
