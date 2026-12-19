"""Read the locked DEV scores and original PAIRs. Send a diagnostic archive to stdout."""
import csv, hashlib, io, json, sys, zipfile
from pathlib import Path
from collections import defaultdict,Counter
from datetime import datetime,timezone,timedelta

root=Path('/home/ma-user/modelarts/user-job-dir/robot/h2_geometry/results')
old=root/'gct_opportunity_dynamics_20261120'
v3=root/'gct_response_handoff_v3_20261121'
p=v3/'complete32'
sources={}
def read(path):
    raw=path.read_bytes()
    sources[str(path)]=hashlib.sha256(raw).hexdigest()
    return raw.decode()
def csvrows(n):return list(csv.DictReader(io.StringIO(read(p/n))))
candidates=csvrows('candidates.csv');scores=csvrows('candidate_ranks.csv');selections=csvrows('SELECTOR_PER_WORLD.csv')
folds={(r['method'],r['task']):r['threshold'] for r in json.loads(read(p/'model_metadata.json'))['folds']}
read(v3/'matched_basis_value_v3.py')
gains={};zero={};task={};resc=set();partial=set()
for c in candidates:
    w,t,a=c['world'],int(c['cut']),c['arm']
    gains[w,t,a]=int(c['gain']);zero[w,t,a]=bool(int(c['zero']));task[w]=int(c['task'])
    if gains[w,t,a]>0:resc.add(w)
    if c['complete']!='1':partial.add(w)
assert not partial and len(task)==32 and len(gains)==768 and len(resc)==4
for w,t in sorted({(w,t) for w,t,a in gains}):
    pair=json.loads(read(old/'terminal_d1_fixed6'/w/f'cut{t:03d}'/'PAIR.json'))
    assert pair['completed'] and pair['recorded_branches']==16
    for c in pair['rows']:assert c['closed_delta']==gains[w,t,c['arm']]
selected={(r['method'],r['world']):r for r in selections}
ranked=defaultdict(list)
for s in scores:
    m,w,t,a=s['method'],s['world'],int(s['cut']),s['arm']
    assert float(s['utility'])==min(0,2*gains[w,t,a])+max(0,gains[w,t,a])
    if not zero[w,t,a]:ranked[m,w,t].append((a,float(s['estimate'])))
for q in ranked.values():q.sort(key=lambda v:(-v[1],v[0]))
audit=[];checkpoints=[];diagnostics=[];outcomes=[]
for m in sorted({m for m,w in selected}):
    for w in sorted(task):
        ts=sorted(t for (model,world,t) in ranked if model==m and world==w)
        th=folds[m,task[w]]
        def replay(thresh):
            for t in ts:
                a,v=ranked[m,w,t][0]
                if v>thresh:return t,a,v
            return None,'noop',None
        t0,a0,score=replay(th)
        actual=selected[m,w]
        assert (t0,a0)==(int(actual['cut']) if actual['cut'] else None,actual['arm'])
        assert int(actual['net'])==(gains[w,t0,a0] if t0 is not None else 0)
        for rule,result in [('archived_threshold',(t0,a0,score)),('threshold_zero',replay(0.)),('first_cut_top',(ts[0],*ranked[m,w,ts[0]][0]))]:
            t,a,v=result;g=gains[w,t,a] if t is not None else 0
            outcomes.append(dict(model=m,rule=rule,world=w,task=task[w],cut=t,action=a,score=v,edit=int(t is not None),R=int(g>0),H=int(g<0),net=g,utility=min(0,2*g)+max(0,g)))
        if w not in resc:continue
        for t in ts:
            group=ranked[m,w,t];top,maximum=group[0];hits=[(a,v) for a,v in group if gains[w,t,a]>0]
            checkpoints.append(dict(model=m,world=w,step=t,cohort=actual['cohort'],threshold=th,rescuing_arms=len(hits),best_rescue_arm=hits[0][0] if hits else None,best_rescue_score=hits[0][1] if hits else None,top_arm=top,top_score=maximum,top_gain=gains[w,t,top],any_score_passes=maximum>th,visited=t0 is None or t<=t0,actual_step=t0,actual_arm=a0,actual_score=score))
            for rank,(a,v) in enumerate(group,1):
                audit.append(dict(model=m,world=w,task=task[w],cohort=actual['cohort'],step=t,arm=a,score=v,threshold=th,margin_over_threshold=v-th,rank_including_tiebreak=rank,gain=gains[w,t,a],passes=v>th,visited=t0 is None or t<=t0,actually_chosen=(t,a)==(t0,a0)))
for m,rule in sorted({(r['model'],r['rule']) for r in outcomes}):
    g=[r for r in outcomes if r['model']==m and r['rule']==rule]
    diagnostics.append(dict(model=m,rule=rule,worlds=len(g),**{k:sum(r[k] for r in g) for k in ['edit','R','H','net','utility']}))
fixed=[]
for a in sorted({a for w,t,a in gains}):
    g=[gains[w,12,a] for w in task];assert not any(zero[w,12,a] for w in task)
    fixed.append(dict(action=a,step=12,worlds=len(g),R=g.count(1),H=g.count(-1),net=sum(g)))
def dump(rows):
    buf=io.StringIO();out=csv.DictWriter(buf,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows);return buf.getvalue()
bundle=io.BytesIO()
with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
    for n,rr in [('all_scores_four_worlds',audit),('checkpoint_diagnosis',checkpoints),('threshold_sensitivity',diagnostics),('threshold_sensitivity_by_world',outcomes),('fixed_actions_first_cut',fixed)]:
        z.writestr(n+'.csv',dump(rr))
    z.writestr('provenance.json',json.dumps(dict(created=datetime.now(timezone(timedelta(hours=8))).isoformat(),files=sources,verified_selections=len(selected),labels='Closed-loop rescue/harm vs same-cut NOOP; one edit at most. Scores are expected utility, not probabilities. Other thresholds and the first-cut rule are post hoc DEV-only sensitivity checks, with unchanged model predictions.',methods={'M2':'nonlinear direct value','M3':'linear R1 student','M4':'even J3 student'}),indent=2))
sys.stdout.buffer.write(bundle.getvalue())
