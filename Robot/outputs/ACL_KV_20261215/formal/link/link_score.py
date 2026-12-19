"""Join sealed per-start choices to observed, fully audited fixed-controller results."""
from stats import *
from link_freeze import dest,save
def main():
    archive=P/'records'
    frozen=json.loads((dest/'freeze.json').read_text())
    for f,h in frozen['files'].items():assert sha(Path(f))==h
    assert (archive/'closed_done').is_file() and (archive/'plus_done').is_file()
    lines=(archive/'plus_tables.sha').read_text().strip().splitlines()
    for line in lines:
        h,f=line.split();assert sha(archive/Path(f).relative_to(P))==h
    spec=json.loads((P/'link_plan.json').read_text())
    picks=list(csv.DictReader(open(dest/'picks.csv')))
    episodes=list(csv.DictReader(open(archive/'phase2/episodes.csv')))
    lookup={(r['uid'],r['method']):r for r in episodes}
    assert len(episodes)==len(lookup)==26000
    totals=[];effects=[];percase=[]
    for pool,ms in spec['pools'].items():
        rows=[r for r in picks if r['pool']==pool]
        assert [r['uid']for r in rows]==probes
        methods=[m for m in rows[0]if m not in ['uid','pool']]
        outcomes={};chosen={}
        match={}
        for k in methods+['Always-'+m for m in ms]+['SuccessOracle']:
            vals=[];selected=[];eq=[]
            for uid,r in zip(probes,rows):
                ref=lookup[uid,'full']
                if k=='SuccessOracle':m=max(ms,key=lambda u:int(lookup[uid,u]['success']))
                elif k.startswith('Always-'):m=k[7:]
                else:m=r[k]
                assert m in ms
                x=lookup[uid,m];assert 16*int(x['cache_bytes'])==int(pool[-1])*int(ref['cache_bytes'])
                selected.append(m);vals.append(int(x['success']));eq.append(int(x['first_ids']==ref['first_ids']))
            outcomes[k]=np.array(vals);chosen[k]=np.array(selected);match[k]=np.array(eq)
            totals.append(dict(pool=pool,rule=k,hits=sum(vals),n=len(vals),success=np.mean(vals),first_sequence_agreement=np.mean(eq)))
        for rule in ['Fit2','F-TV-risk']:
            against=([m for m in outcomes if m not in ('Fit2','SuccessOracle')] if rule=='Fit2' else ['F-TV-'+m for m in ['direct','mean','F','FP16max','exp16']])
            for ref in against:
                delta=outcomes[rule]-outcomes[ref];flip=chosen[rule]!=chosen[ref]
                assert np.all(flip | (delta==0))
                z=compare(outcomes[rule],outcomes[ref])
                effects.append(dict(pool=pool,rule=rule,reference=ref,changed=flip.sum(),wins=z['wins'],losses=z['losses'],ties=z['ties'],rate=z['ref'],baseline=z['candidate'],delta=z['improvement'],lo95=z['lo95'],hi95=z['hi95']))
                for i in np.where(flip)[0]:
                    percase.append(dict(uid=probes[i],pool=pool,rule=rule,reference=ref,chosen=chosen[rule][i],other=chosen[ref][i],won=outcomes[rule][i],other_won=outcomes[ref][i],first=match[rule][i],other_first=match[ref][i]))
    for k,a in [('policy_rates',totals),('policy_pairs',effects),('switches',percase)]:save(k+'.csv',a)
if __name__=='__main__':main()
