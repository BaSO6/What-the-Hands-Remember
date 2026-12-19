from stats import *
from active import probes as select,predict,scores
from probe_rule import verify,choose,corrected
def main():
    prior=fit('fit2');rows=[];err=[]
    for v in ('second','third'):
        path=Path('next/remote')/(v+'_eval')
        files=sorted(path.glob('*_?_?.npz'))
        for f in files:
            a=load(f);d=load(path.with_name(v+'_motion')/f.name)
            assert np.array_equal(a['seq'],d['seq'])
            q=events(np.stack([a['base'][3],*a['p'][:,3]]))[1]
            cmd=a['commands'];z=prior(cmd)
            for b in ['3','4']:
                ids=[j for j,m in enumerate(a['labels']) if m[-1]==b and m!='F3144']
                if not ids:continue
                delta=q[1:][ids]-q[0]
                if len(delta)<3:continue
                truth=norm(d['x'],delta)
                err.append(verify(delta,z))
                for budget in [4,8]:
                    acq=choose(cmd,q[0],delta,z,budget,1771+len(rows)//2)
                    vals=scores({'Fit2':z,**{k:corrected(cmd,z,v,d['x'][v]) for k,v in acq.items()}},delta)
                    assert np.allclose(vals['Fit2'],norm(z,delta),atol=1.e-10)
                    rows.append(dict(set=v+str(b),uid=f.stem,probes=budget,**{k:truth[w.argmin()]-truth.min() for k,w in vals.items()}))
        print('checked',v,len(files))
    print('maximum gradient mismatch',max(err))
    with open('formal/probe_development.csv','w')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for budget in [4,8]:
        for cohort in ['second4','second3','third3','all']:
            x=np.array([[v[k]for k in vals]for v in rows if v['probes']==budget and (cohort=='all'or v['set']==cohort)])
            hits=(x==0.).sum(0);avg=x.mean(0)
            print(budget,cohort,len(x),[(list(vals)[k],int(hits[k]),round(1.e6*float(avg[k]),4))for k in [0,1,*avg.argsort()[:3]]])
if __name__=='__main__':main()
