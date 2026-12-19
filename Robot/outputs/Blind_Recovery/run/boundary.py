from evaluate import *
def boundary():
    endpoints,raw=prep();new=np.zeros_like(endpoints);ids=set()
    for x in csv.DictReader(open('phys/blindshift/endpoints.csv')):
        i,j=int(x['scene']),int(x['action'])
        assert i<24 and raw[i]['physical_id']==x['physical_id'] and (i,j)not in ids
        ids.add((i,j))
        new[i,j]=[int(x['success'+str(v)])for v in range(3)]
    assert len(ids)==144
    both=np.stack([endpoints,new])[:,:24]
    res={'scenes':24,'pairs':72,
         'stable_reachable':int(both[0].max(1).sum()),
         'shift_reachable':int(both[1].max(1).sum()),
         'paired_success_same_action':int((both[0]*both[1]).max(1).sum()),
         'blind_max':int(both.sum(0).max(1).sum()),
         'informed_max':int(both.max(2).sum())}
    for m in ['gemma','qwen']:
        I,a,y,rr=extract('main',m,endpoints,raw)
        use=np.where(I['scene']<24)[0]
        def eval0(k):
            n=both[:,I['scene'][use],a[k][use],I['target'][use]]
            v=both[:,I['scene'][use],a[k][use]^1,I['target'][use]]
            return dict(stable=int(n[0].sum()),shift=int(n[1].sum()),blind=int(n.sum()),flip_if_shift=int(n[0].sum()+v[1].sum()))
        res[m]={k:eval0(k)for k in ['inverse12','parse12','verify12','full_perfect']}
    res['main_pairs']=len(use)
    res['main_blind_max']=int(both.sum(0).max(1)[I['scene'][use],I['target'][use]].sum())
    res['main_informed_max']=int(both.max(2).sum(0)[I['scene'][use],I['target'][use]].sum())
    return res
if __name__=='__main__':
    data=boundary()
    file=Path('results/boundary.json')
    if '--verify'in sys.argv:assert data==json.loads(file.read_text())
    else:file.write_text(json.dumps(data,indent=2))
    print(data)
