"""Precompute choices without reading any outcome files."""
import stats as st
from stats import *
import datetime
dest=P/'link'
def save(filename,rows):
    f=dest/filename
    with f.with_suffix('.tmp').open('w') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    f.with_suffix('.tmp').replace(f)
def main():
    dest.mkdir(exist_ok=True)
    assert not (dest/'freeze.json').exists()
    prior=fit('fit2');w=np.loadtxt('frozen_response.csv',delimiter=',');lin=calibrate()
    st.P=P/'forensics'
    spec=json.loads((P/'link_plan.json').read_text())
    st.C['pools']=spec['pools']
    records=[]
    for i,uid in enumerate(probes):
        _,choices,_=one(uid,prior,lin,w)
        a=load(st.P/'panel'/(uid+'.npz'))
        z=events(np.stack([a['base'],*a['p']]))[0]
        for pool,ms in spec['pools'].items():
            idx=np.array([labels.index(m)+1 for m in ms])
            found={r['method']:r['pick'] for r in choices if r['pool']==pool}
            assert len(found)==14
            for j,k in enumerate(a['paths']):
                if k in ('N','native_copy'):continue
                tv=abs(z[idx,j]-z[0,0]).sum(-1)/2
                found['F-TV-'+k]=ms[tv.argmin()]
            assert found['Joint TV']==ms[(abs(z[idx,3]-z[0,3]).sum(-1)/2).argmin()]
            records.append(dict(uid=uid,pool=pool,**found))
        if i%200==0:print(i,uid,flush=True)
    assert len(records)==8000
    save('picks.csv',records)
    files=[P/f for f in ('link_plan.json','link_freeze.py','link_score.py','stats.py','choose.py','cal.npz','fit2.npz','plan.json','link/picks.csv')]+[Path('frozen_response.csv'),Path('summary.py')]
    note=dict(created=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds'),files={str(f):sha(f) for f in files})
    (dest/'freeze.json').write_text(json.dumps(note,indent=2))
    print('sealed',note['created'],note['files']['formal/link/picks.csv'])
if __name__=='__main__':main()
