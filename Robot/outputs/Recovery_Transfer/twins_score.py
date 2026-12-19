"""Finite, equally weighted material intervention grid and full-record equality."""
import csv,json,sys,itertools
from pathlib import Path
import numpy as np
from memory import digest,unpack
from collections import defaultdict

def calc(src,out):
    src=Path(src);out=Path(out)
    files=sorted(src.glob('*.json'))
    assert len(files)==310
    prior=list(csv.DictReader(open('audit/replay31.csv')))
    methods=np.load('predictions_dev/legacy.npz')
    subjects={(int(v['scene']),int(v['slot'])):v for v in prior}
    alleq=defaultdict(list)
    cases=defaultdict(list)
    body={};details=[];archives={}
    for f in files:
        d=json.loads(f.read_text())
        b=f.with_suffix('.bin').read_bytes()
        assert digest(b)==d['sha']
        key=d['scene'],d['slot']
        a,s=list(unpack(b))[d['slot']]
        assert d['actions']==a.tolist()
        assert np.isin(d['outcomes'],[0,1]).all() and len(d['outcomes'])==15
        assert d['outcomes']==[int(m['success']) for m in d['branches']]
        if d['world']=='original':
            assert np.flatnonzero(d['outcomes']).tolist()==list(map(int,subjects[key]['successful'].split()))
            assert np.load('data/legacy.npz')['sha256'][key[0]].decode()==d['sha']
        body[f.stem]=d
        cases[key].append(f.stem)
        # Group on *bytes* rather than assuming a floating-point tolerance.
        alleq[(*key,b)].append(f.stem)
        archives[d['sha']]=np.frombuffer(b,dtype='u1')
    assert set(cases)==set(subjects) and all(len(v)==10 for v in cases.values())
    def wins(u):return np.array(body[u]['outcomes'],int)
    conflicts=[];changed=[];groups=[];pairs=[];excess=0;count_equal=0
    target_info={k:{'distinct_records':0,'excess':0,'original_group_size':0,'original_group_irreducible':0,
                    'different_values':0,'opposite_choices':0} for k in cases}
    for (i,k,b),names in alleq.items():
        n=len(names)
        yy=np.stack([wins(u) for u in names])
        oracle=int(yy.any(1).sum())
        common=int(yy.sum(0).max())
        loss=oracle-common
        excess+=loss
        target_info[i,k]['distinct_records']+=1
        target_info[i,k]['excess']+=loss
        original=next((u for u in names if body[u]['world']=='original'),None)
        if original:
            target_info[i,k]['original_group_size']=n
            target_info[i,k]['original_group_irreducible']=loss
        if n>1:
            groups.append(dict(scene=i,slot=k,sha=digest(b),members=names,
                worlds=n,raw_public_hashes=len({body[u]['public_sha'] for u in names}),
                oracle=oracle,common_success=common,loss=loss,
                common_to_all_solvable=np.flatnonzero(yy[yy.any(1)].all(0)).tolist() if oracle else []))
        for ua,ub in itertools.combinations(names,2):
            count_equal+=1
            va,vb=wins(ua),wins(ub)
            if np.array_equal(va,vb):continue
            target_info[i,k]['different_values']+=1
            tag='solvability' if not (va.any() and vb.any()) else ('disjoint' if not (va&vb).any() else 'shared')
            if tag=='disjoint':
                target_info[i,k]['opposite_choices']+=1
                conflicts.append((ua,ub))
            pairs.append([i,k,ua,ub,tag,int(body[ua]['public_sha']==body[ub]['public_sha']),digest(b)])
    row=[]
    for (i,k),t in sorted(target_info.items()):
        v=subjects[i,k]
        row.append(dict(scene=i,slot=k,prior_probe_contact=int(v['any_probe_contact']),original_rescued=int(v['rescued']),**t))
    summary=dict(previous_targets=len(cases),worlds=len(files),probes=12*len(files),scored_interventions=15*len(files),
             distinct_archives=len(alleq),repeated_cells=len(groups),membership=sum(g['worlds'] for g in groups),
             repeated_originals=sum(r['original_group_size']>1 for r in row),
             repeated_with_different_values=sum(r['different_values']>0 for r in row),
             equal_pairs=count_equal,all_within_target_pairs=len(cases)*45,
             value_changing_pairs=len(pairs),solvability_pairs=sum(r[4]=='solvability' for r in pairs),
             changed_shared_pairs=sum(r[4]=='shared' for r in pairs),
             disjoint_pairs=len(conflicts),raw_equal_disjoint_pairs=sum(r[4]=='disjoint' and r[5] for r in pairs),
             irreducible_cells=sum(g['loss']>0 for g in groups),
             irreducible_targets=sum(r['excess']>0 for r in row),
             original_in_irreducible_cell=sum(r['original_group_irreducible']>0 for r in row),
             original_remaining_in_irreducible_cell=sum(r['original_group_irreducible']>0 and not r['original_rescued'] for r in row),
             total_solvable=sum(int(wins(u).any()) for u in body),
             unavoidable_misses_in_grid=excess,grid_loss_pp=round(100*excess/len(files),5))
    compact={u:{k:v for k,v in d.items() if k!='branches'} for u,d in body.items()}
    out.mkdir(exist_ok=True,parents=True)
    for fn,d in [('groups',groups),('worlds',compact),('summary',summary)]:
        (out/(fn+'.json')).write_text(json.dumps(d,sort_keys=True,indent=1)+'\n')
    with (out/'cases.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(row[0]),lineterminator='\n')
        w.writeheader();w.writerows(row)
    with (out/'changed_pairs.csv').open('w',newline='') as fp:
        w=csv.writer(fp,lineterminator='\n')
        w.writerow(['scene','slot','a','b','change','same_full_public_hash','archive_sha256'])
        w.writerows(pairs)
    np.savez_compressed(out/'archives.npz',**archives)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':calc(*sys.argv[1:])
