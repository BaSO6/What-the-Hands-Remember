"""Absolute rates and matched switches. One row per trial, never per independent scene."""
import csv, itertools, statistics as st, json
def report(rows,path):
    idx={}
    for r in rows:
        k=tuple(r[x] for x in ['scene','history','round','target','family','template'])
        pair=idx.setdefault(k,{})
        assert r['arm'] not in pair
        pair[r['arm']]=r
    assert all(set(p)=={'short','long'} for p in idx.values())
    out={}
    for family in ('B','T','all'):
        pairs=[p for k,p in idx.items() if k[4]==family or family=='all']
        agg=dict(reads_per_budget=len(pairs),scenes=len({p['short']['scene']for p in pairs}))
        for arm in ('short','long'):
            sub=[p[arm]for p in pairs]
            ok=[q for q in sub if q['correct']]
            agg[arm]=dict(success=st.mean(r['success']for r in sub),correct=st.mean(r['correct']for r in sub),
                     success_given_correct=st.mean(r['success']for r in ok) if ok else None,
                     invalid_memory_read_fraction=st.mean(r['writer_invalid'] for r in sub),
                     invalid_answer_fraction=st.mean(r['reader_invalid'] for r in sub))
        for i,j,s in [(0,0,'both_fail'),(0,1,'long_only'),(1,0,'short_only'),(1,1,'both_success')]:
            agg[s]=sum(p['short']['success']==i and p['long']['success']==j for p in pairs)
        out[family]=agg
    groups={}
    for p in idx.values():
        for arm,r in p.items():
            k=tuple(r[x]for x in ['scene','history','round','target','arm'])
            groups.setdefault(k,{'B':[],'T':[]})[r['family']].append(r['success'])
    for arm in ['short','long']:
        family=[v for k,v in groups.items()if k[-1]==arm]
        assert all(len(v['B'])==len(v['T'])==3 for v in family)
        out['all'][arm]['both_family_success_over_9_cross_pairs']=st.mean(st.mean(g['B'])*st.mean(g['T'])for g in family)
        out['all'][arm]['all_six_pass']=st.mean(all(g['B']+g['T'])for g in family)
    path.write_text(json.dumps(out,indent=2)+'\n')
