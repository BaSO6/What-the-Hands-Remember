"""Descriptive, unregistered audits. Does not change the primary predictions."""
from factorial import *
from collections import Counter
def bootstrap_dif(y,b):
    return diff(np.array(y,float),np.array(b,float))
def inspect_model(m):
    obj={'P0':{},'P2':{}}
    for tag in ['rich','tail','last','null']:
        raw=bank(m,'p0')
        val,tok=read_scores(m,'p0',tag)
        y,s,t=eval_choice(val)
        alternatives=np.stack([eval_choice(val,shift=r)[0]for r in range(4)])
        assert np.allclose(alternatives.sum(0),1)
        head=Counter(r['top']for key,r in raw.items() if key[0]==tag)
        best=val==val.max(2,keepdims=True)
        lt=(best&(np.arange(4)==GT[...,None])).sum(-1)
        fair=float(np.mean(lt/best.sum(-1)))
        obj['P0'][tag]=dict(**tok,free_first_words=head.most_common(8),tie_fair=fair,
            balanced_relink=float(alternatives.mean()),all_shift_success=[int(v.sum()) for v in alternatives])
    yr=eval_choice(read_scores(m,'p0','rich')[0])[0]
    yt=eval_choice(read_scores(m,'p0','tail')[0])[0]
    obj['rich_vs_tail']=bootstrap_dif(yr,yt)
    return obj
def details():
    check(R/'p2.lock')
    chars=read(R/'p2.json')
    answers=read(R/'decisions.json')
    result={}
    with (R/'by_question.csv').open('w',newline='')as f,(R/'comparisons.csv').open('w',newline='')as fd:
        w=csv.writer(f);wd=csv.writer(fd)
        w.writerow(['model','group','target_slot','target_episode','wording','both_text_reviewers','method','chosen_slot','chosen_episode','return_pass','text'])
        wd.writerow(['model','method','successes','total','percent','calls','tokens','both_successes_percent','ties','full_minus_method_pp','low_pp','high_pp','saved','harmed'])
        review=np.array(read(R/'review1.json'))*np.array(read(R/'review2.json'))
        questions=read(R/'questions.json')
        for m in models:
            obj=result[m]=inspect_model(m)
            slots={k:np.asarray(v) for k,v in answers[m].items()}
            yy={k:E[G[np.arange(N)[:,None],v],TID].astype(int)for k,v in slots.items()}
            ref=yy['W11'];d=chars[m]
            yt=eval_choice(read_scores(m,'p0','tail')[0])[0]
            obj['vs_one_per_job']=bootstrap_dif(ref,yt)
            obj['gaps']={}
            for k,y in yy.items():
                info=d['methods'][k]
                assert y.sum()==info['success_count']
                delta=bootstrap_dif(ref,y)
                obj['gaps'][k]=delta
                wd.writerow([m,k,int(y.sum()),y.size,round(100*y.mean(),3),info['calls'],info['tokens'],round(100*info['both'],3),info['tied'],round(100*delta['avg'],3),*[round(x*100,3) for x in delta['ci']],delta['saves'],delta['harms']])
                for g,h in np.ndindex(y.shape):
                    t,q=divmod(h,2);s=slots[k][g,h]
                    w.writerow([m,g,t,G[g,t],q,review[g,t],k,s,G[g,s],int(y[g,h]),questions[g][t][q]])
            c=yy[d['best']]
            obj['possible_if_all_correct']=int(c.size-c.sum())
            obj['gain_if_oracle_method']=float((np.max(np.stack(list(yy[k] for k in ['U11','W01','W10',d['best'],'W11'])),axis=0)-c).mean())
            obj['movement']=dict()
            for name in ('W11','U11','W01','W10',d['best']):
                y=yy[name];s=slots[name];z=G[np.arange(N)[:,None],s]
                assert np.array_equal(y,E[z,TID])
                obj['movement'][name]=dict(wins_all=int(y.sum()),lose_all=int(y.size-y.sum()),shifted=[int(E[G[np.arange(N)[:,None],(s+j)%4],TID].sum())for j in range(4)])
            obj['attribution_checks']={'correct_vs_wrong_neutral':bootstrap_dif(ref,yy['W-wrongA']),
                 'correct_vs_cyclic_binding':bootstrap_dif(ref,yy['W-wrongLink'])}
            cmp=yy['U-direct']-yy['W-direct']
            obj['W_vs_U_direct']=bootstrap_dif(yy['W-direct'],yy['U-direct'])
            obj['repeated']=dict(complementary_wins=int(((ref==1)&(c==0)).sum()),reversed=int(((ref==0)&(c==1)).sum()))
            for name,u in answers[m].items():
                assert len(u)==N
    (R/'diagnostic.json').write_text(json.dumps(result,ensure_ascii=False,indent=1))
if __name__=='__main__':details()
