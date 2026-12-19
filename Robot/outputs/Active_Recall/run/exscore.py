from explan import *
import csv
from reader import field
assert sha(Z/'key.json')=='8e13413f992db7b2629ca20aea64e7e12bd792d137faec74986b6894fde43e04'
KEY={r['text']:r for r in json.loads((Z/'key.json').read_text())}
def can(x):return tuple(sorted(x[:2])+list(x[2:]))
ix=np.array([list(map(can,M)).index(can(KEY[x]['rule']))for x in QS])
assert np.array_equal(np.bincount(ix),np.full(24,3))
e=np.load(Z/'phys/endpoints.npy')
s=np.load(Z/'phys/sensors.npy')>0
D=np.array([mixture(w,old,'queue')for w,old in M0])
# Map each possible environment outcome to its precommitted policy branch.
masks=np.array([[num(old)^k for k in st]for (w,old),st in zip(M0,ST)])
assert np.array_equal(s[np.arange(256)[:,None],masks],SG)
wt=D[np.arange(256)[:,None],masks]*(PR>0)
assert np.allclose(wt.sum(1),1)
wt=wt[64:,None,None,:]
goal=FUNC[64:,ix]//2
h=np.arange(64,256)[:,None,None,None]
mask=masks[64:,None,None,:]
rng=np.random.default_rng(81720)
bh=rng.multinomial(192,np.ones(192)/192,10000)/192
br=rng.multinomial(24,np.ones(24)/24,10000)/24
def sql(a):
    return np.sum(a*wt,axis=-1)
def boot(a):
    mat=np.stack([a[:,ix==q].mean((1,2))for q in range(24)],axis=-1)
    return ((bh@mat)*br).sum(1)
def ci(a):return np.percentile(a,[2.5,97.5]).tolist()
def pair(value,key,base):
    y,c,_,u=value[key];b,d,_,v=value[base]
    ce=boot(c);de=boot(d)
    return dict(pp=100*(y-b).mean(),pp_ci=ci(100*boot(y-b)),save=100*(1-c.mean()/d.mean()),
       save_ci=ci(100*(1-ce/de)),double_cost_diff=ci(2*ce-de),gain=sql((u>v)*1.).mean()*100,harm=sql((u<v)*1.).mean()*100,
       mean_pass=bool(y.mean()>=b.mean()-1e-12 and 2*c.mean()<=d.mean()+1e-12),full_ci_pass=bool(ci(100*boot(y-b))[0]>=0 and ci(2*ce-de)[1]<=0))
def scores_for(m):
    x=dict(np.load(Z/m/'decisions.npz'))
    values={};res={};rate={}
    for k in ['raw','temp','fit','hard_fit']:
        rate[k]=dict(rule_correct=int((x[k].argmax(1)==ix).sum()),brier=float(np.mean(((x[k]-np.eye(24)[ix])**2).sum(1))))
    for k in sorted(x):
        if not k.endswith('_a'):continue
        name=k[:-2];a=x[k][64:];p=x[name+'_p'][64:];n=nread(p)
        wins=e[h,mask,a,goal]
        y,c,r=map(sql,[wins,n,n>0]);values[name]=(y,c,r,wins)
        res[name]=dict(success=y.mean(),reads=c.mean(),any=r.mean(),act=sql(a==FUNC[64:,ix]).mean(),
         per_task=np.stack([y.mean((0,1)),c.mean((0,1)),r.mean((0,1))],axis=1).tolist(),
         per_style=[dict(success=y[:,[KEY[t]['style']==j for t in QS]].mean(),reads=c[:,[KEY[t]['style']==j for t in QS]].mean())for j in range(3)])
    comparisons={k:pair(values,'fit_budget',k)for k in values if k!='fit_budget'}
    extra={k:pair(values,*k.split('-'))for k in ['fit_free-raw_free','fit_free-fit_prompt','raw_free-raw_prompt','fit_budget-hard_fit_budget','fit_budget-raw_budget','fit_budget-fit_one']}
    return dict(summary=res,compare=comparisons,ablation=extra,rate=rate)
def evaluate():
    result={}
    for m in ['gemma','qwen']:
        d=scores_for(m);result[m]=d
        print(m,d['rate'])
        for k,v in d['summary'].items():
            print(k,*(round(v[l],5)for l in ['success','reads','any']))
        for b in ['raw_prompt','fit_prompt','hard_fit_risk','raw_ours']:
            print(b,d['compare'][b])
    f=Z/'report.json'
    from check_platform import compare
    if '--verify'in sys.argv:
        assert compare(json.loads(f.read_text()),result)<1e-10
    else:
        f.write_text(json.dumps(result,indent=1))
        with open(Z/'score.csv','w')as file:
            w=csv.writer(file);w.writerow(['model','method','success','local_reads','any_read','action_correct'])
            for m,d in result.items():
                for k,v in d['summary'].items():w.writerow([m,k,v['success'],v['reads'],v['any'],v['act']])
    return result
if __name__=='__main__':evaluate()
