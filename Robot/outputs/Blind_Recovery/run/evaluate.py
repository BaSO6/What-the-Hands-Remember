from newdecide import *
import csv,sys
from collections import Counter
from seal import encode
from bytes import packs
def prep():
    raw=[json.loads(x)for x in Path('phys/public.jsonl').read_text().splitlines()]
    assert sha(Path('phys/public.jsonl'))==json.loads(Path('results/test.lock').read_text())['source']
    assert b''.join(encode(x['history'])for x in raw)==Path('results/test.bin').read_bytes()
    for k,s in packs():assert Path(f'results/{k}.bin').read_bytes()==s
    endpoints=np.zeros((192,6,3),int)
    pairs=set()
    for x in csv.DictReader(open('phys/endpoints.csv')):
        i,j=int(x['scene']),int(x['action'])
        assert raw[i]['physical_id']==x['physical_id'] and j==2*int(x['slot'])+int(x['direction'])
        assert (i,j)not in pairs;pairs.add((i,j))
        endpoints[i,j]=[int(x['success'+str(v)])for v in range(3)]
    assert len(pairs)==1152
    return endpoints,raw
def extract(panel,m,endpoints,raw):
    new=panel=='new'
    data=json.loads(Path('results/'+('new_'if new else '')+'decisions.json').read_text())[m]
    dictionary={r['text']:r for r in tab('novel_language'if new else 'held_language')}
    if new:
        N,T=plan();menu=N['menu'];K=actions(menu);s=N['episodes']
    else:
        T={r['id']:r['text']for r in tab('questions')};menu=R;K=AA;s=tab('episodes')
    mem=getmem();info=[];rr=[];out=[];success=[];rrkeys=list(next(iter(data['rules'].values())))
    assert [[row['scene'],row['id']]for row in data['rows']]==s
    assert len(set(tuple(x)for x in s))==len(s)
    assert len(T)==len(dictionary)==len(set(id for h,id in s))
    for idx,t in T.items():
        r=dictionary[t];j=menu.index(r['rule']);pred=data['rules'][str(idx)]
        rr.append(dict(id=idx,text=t,rule=j,style=r['style'],**{x:int(pred[x]==j) for x in rrkeys},in8=int(new or j in data['signals'][str(idx)]['short'])))
    for row in data['rows']:
        h,ix,a=row['scene'],row['id'],row['actions']
        r=dictionary[T[ix]];j=menu.index(r['rule'])
        w,sg=mem['full'][h];target=int(K[j,w]);correct=act(target,sg)
        # Independent target by sorting the original trajectory summaries and filtering prior to selection.
        hist=raw[h]['history']
        p=[[x['slot']for x in hist]]+[[x['slot']for x in sorted(hist,key=lambda u:abs(u[k]))]for k in ['signed_mm','distance_mm']]
        b,c,d,e=r['rule']
        if new:
            xs=[p[i//3][i%3]for i in r['rule']]
            truth=xs[2]if xs[0]==xs[1]else xs[3]
            group='true'if xs[0]==xs[1]else 'false'
        else:
            if b<0:truth=p[d][e]
            else:truth=[x for x in p[d]if x!=p[b][c]][e//2]
            group='single'if b<0 else 'compound'
        assert target==truth and sg[target]==int(next(x for x in hist if x['slot']==target)['signed_mm']>0)
        for k,vals in mem.items():
            w0,sg0=vals[h]
            a[k+'_perfect']=act(K[j,w0],sg0)
        a['opposite']=correct^1
        info.append(dict(scene=h,id=ix,rule=j,style=r['style'],group=group,target=target,correct=correct,
            reachable=int(endpoints[h,:,target].max()),world=w))
        out.append(a)
        success.append({n:int(endpoints[h,v,target])for n,v in a.items()})
    def arr(records):return {k:np.array([x[k]for x in records])for k in records[0]}
    return arr(info),arr(out),arr(success),arr(rr)
def dump_csv(path,cols):
    with path.open('w')as f:
        w=csv.writer(f);w.writerow(cols)
        w.writerows(zip(*cols.values()))
def stats(info,a,y,rr):
    grp=info['group'];r=info['rule'];h=info['scene']
    N=len(h);new=N==192
    tests=['direct1','direct6','direct12','parse12','verify12']+(['free12']if new else ['parse2','parse4'])
    best=max(tests,key=lambda k:y[k].sum())
    rng=np.random.default_rng(721)
    def boot(i):
        m=int(i.max())+1
        return rng.multinomial(m,np.ones(m)/m,10000).astype(float)
    bh=boot(h);br=boot(r)
    def compare(k,l):
        d=y[k]-y[l]
        def ci(b,i):
            z=(b@np.bincount(i,weights=d))/(b@np.bincount(i))
            return [round(v,3)for v in (100*np.percentile(z,[2.5,97.5])).tolist()]
        return dict(pp=round(float(d.mean()*100),3),gain=int((d>0).sum()),harm=int((d<0).sum()),by_scene=ci(bh,h),by_rule=ci(br,r),
          by_group={g:round(float(d[grp==g].mean()*100),3) for g in sorted(set(grp))})
    comparisons=[('inverse12',best),('inverse12','verify12'),('inverse12','parse12'),('inverse12','direct12')]
    for b in ['parse12','inverse12','verify12','perfect']:
        comparisons.append(('response_'+b,'rank_'+b))
    comparisons+=[('response_inverse12','response_parse12'),('response_inverse12','rank_parse12')]
    if not new:comparisons+=[('w8','random8'),('wmix12','randommix12'),('mixed12','parse4'),('anchor','w8'),('parse12','noTime_parse12'),('parse12','noSign_parse12'),('inverse12','noSign_inverse12'),('inverse12','noTime_inverse12')]
    else:comparisons+=[('witness','random'),('response_free12','rank_free12')]
    paired={k+'-'+l:compare(k,l)for k,l in comparisons}
    def count(v):return {k:int(x.sum())for k,x in v.items()}
    result=dict(total=N,scenes=len(set(h)),commands=len(rr['id']),reachable=int(info['reachable'].sum()),best_prompt=best,
      rule_correct=count({k:v for k,v in rr.items() if k not in ('id','rule','style','text')}),success=count(y),
      action_correct=count({k:v==info['correct']for k,v in a.items()}),paired=paired)
    for key in ['group','style']:
        result[key]={str(g):dict(n=int((info[key]==g).sum()),success=count({k:v[info[key]==g] for k,v in y.items()}))for g in sorted(set(info[key]))}
    if not new:
        keep=np.array([(R[i][0],R[i][2])==(0,2)for i in rr['rule']])
        result['omitted_rule']={k:int(rr[k][keep].sum())for k in ('anchor','omitted','w8')}
    return result
def evaluate(write=False):
    endpoints,raw=prep();all_res={}
    assert not any(endpoints[i,j,k] for i in range(192)for j in range(6)for k in range(3)if k!=j//2)
    mem=getmem()['full']
    all_res['physics']={'toward':int(sum(endpoints[i,act(j,s),j]for i,(w,s)in enumerate(mem)for j in range(3))),
       'away':int(sum(endpoints[i,act(j,s)^1,j]for i,(w,s)in enumerate(mem)for j in range(3))), 'per_direction':576}
    for panel in ['main','new']:
        for m in ['gemma','qwen']:
            key=panel+'_'+m
            info,a,y,rr=extract(panel,m,endpoints,raw)
            res=stats(info,a,y,rr);all_res[key]=res
            if write:
                base='results/'+key
                dump_csv(Path(base+'_actions.csv'),{**info,**a})
                dump_csv(Path(base+'_scores.csv'),{**info,**y})
                dump_csv(Path(base+'_rules.csv'),rr)
            print(key,'reach',res['reachable'],'best',res['best_prompt'],'success',{k:v for k,v in res['success'].items()if '_'not in k},'rules',res['rule_correct'])
            for k in ['inverse12-'+res['best_prompt'],'response_parse12-rank_parse12','response_inverse12-rank_inverse12']:
                print(k,res['paired'][k])
    print(all_res['physics'])
    path=Path('results/summary.json')
    if write:path.write_text(json.dumps(all_res,indent=2))
    else:assert json.loads(path.read_text())==all_res
    return all_res
if __name__=='__main__':evaluate('--write'in sys.argv)
