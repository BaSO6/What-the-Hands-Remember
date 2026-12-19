"""Offline first-confirmation audit. No inference, random resampling, or new thresholds."""
from collections import Counter, defaultdict
from pathlib import Path
from itertools import combinations, product
import csv, json, hashlib
from design import LABELS, OUTSIDE, METHODS, PRIMARY, get, sign, tiecoin

BASE = Path(__file__).resolve().parents[1]
R = BASE / 'results'
ARMS = list(METHODS) + ['rule', 'current']
COINS = list(product([0, 1], repeat=2))
TRUTH = ['AA','AB','BA','BB']
XS = [(k,g) for k in range(len(OUTSIDE)) for g in TRUTH]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def lines(p):
    return list(map(json.loads, p.read_text().splitlines()))

def scores(tab, arm, w):
    if arm == 'rule':
        return [1 if b == 'A' else -1 for b in (w[0],w[2][0])]
    if arm == 'current':
        return [None,None]
    style, op = METHODS[arm]
    return [get(style,f,w,op,tab) for f in 'bt']

def readout(ds,coin):
    return ''.join(sign(x,c) if x is not None else '?' for x,c in zip(ds,coin))

def add(c,y):
    """y is one 6x4 response table. A tie coin stays fixed across both ends of every contrast."""
    for k in range(len(OUTSIDE)):
        d = {g:y[k,g] for g in TRUTH}
        buckets = defaultdict(list)
        for g,s in d.items():
            buckets[s].append(g)
            c['exact_record'] += (s == g)
            for i,f in enumerate('BT'):
                c[f+'_correct'] += (s[i] == g[i])
        c['groups'] += 1
        c['injective_groups'] += (len(buckets)==4)
        c['perfect_groups'] += (d == {g:g for g in TRUTH})
        # Even a decoder informed of label group, context and tie coin cannot split a bucket.
        # For equally likely records and B/T fields, take the minority count in each bit.
        for bucket in buckets.values():
            c['unavoidable_errors'] += sum(min(sum(g[i]==a for g in bucket) for a in 'AB') for i in range(2))
        for a,b in combinations(TRUTH,2):
            c['pairs'] += 1
            c['collisions'] += d[a] == d[b]
            diff = [j for j in (0,1) if a[j] != b[j]]
            if len(diff) == 2:
                c['double_collisions'] += d[a] == d[b]
                continue
            i = diff[0]
            f = 'BT'[i]
            c[f+'_edges'] += 1
            c[f+'_collisions'] += d[a] == d[b]
            # Each edge contains both values of the relevant bit. No direction is privileged.
            c[f+'_changed'] += d[a][i] != d[b][i]
            c[f+'_changed_correct'] += d[a][i]==a[i] and d[b][i]==b[i]
            c[f+'_changed_reversed'] += d[a][i]==b[i] and d[b][i]==a[i]
            v = 1-i
            c[f+'_other_changed'] += d[a][v] != d[b][v]
            c[f+'_other_stayed_correct'] += d[a][v]==d[b][v]==a[v]
    for g in TRUTH:
        for k,h in combinations(range(len(OUTSIDE)),2):
            a,b = y[k,g], y[h,g]
            c['outside_pairs'] += 1
            c['outside_changed'] += a != b
            c['outside_stayed_correct'] += a == b == g
            for i,f in enumerate('BT'):
                c['outside_'+f+'_changed'] += a[i]!=b[i]

def finish(c):
    for f in 'BT':
        if not c['missing_records']:
            assert c[f+'_changed'] == c[f+'_changed_correct'] + c[f+'_changed_reversed']
    assert c['collisions']==c['double_collisions']+c['B_collisions']+c['T_collisions']
    m={k:v/len(COINS) for k,v in c.items()}
    n=m['groups']*4
    m['n_records']=n
    m['collision_rate']=m['collisions']/m['pairs']
    m['outside_switch_rate']=m['outside_changed']/m['outside_pairs']
    m['minimum_field_error_rate']=m['unavoidable_errors']/(2*n)
    m['exact_record_rate']=m['exact_record']/n if not m['missing_records'] else None
    if not m['missing_records']:
        m['literal_field_error_rate']=1-(m['B_correct']+m['T_correct'])/(2*n)
        assert m['literal_field_error_rate']+1e-12>=m['minimum_field_error_rate']
    else:
        m['literal_field_error_rate']=None
        # No written identity exists for the current-layout-only policy.
        for k in list(m):
            if 'correct' in k or 'reversed' in k or k=='exact_record':
                m[k]=None
    return m

def audit_model(model,tables,ev,rec,questions,ep):
    reports={}
    for index,arm in enumerate(ARMS):
        counts=Counter()
        per_label={}
        cache={}
        for lab,tab in tables.items():
            local=Counter()
            for k,g in XS:
                l,r=OUTSIDE[k]
                w=(g[0],l,'AB' if g[1]=='A' else 'BA',r)
                ds=cache[lab,k,g]=scores(tab,arm,w)
                local['missing_records']+=len(COINS)*(arm=='current')
                local['ties_B']+=len(COINS)*(ds[0]==0)
                local['ties_T']+=len(COINS)*(ds[1]==0)
            for coin in COINS:
                add(local, {(k,g):readout(cache[lab,k,g],coin) for k,g in XS})
            counts.update(local)
            v=finish(local)
            per_label[lab]={k:v[k] for k in ['collisions','exact_record','B_correct','T_correct','B_changed_correct','T_changed_correct','B_changed_reversed','T_changed_reversed','outside_changed','minimum_field_error_rate']}
        stats=finish(counts)
        assert stats['pairs']==360 and stats['n_records']==240 and stats['outside_pairs']==600
        assert stats['B_edges']==stats['T_edges']==120
        # Restore the locked scene-specific tie bits for the physical evaluation only.
        for s,(e,z) in enumerate(zip(ev,rec)):
            assert e['scene']==z['scene']==s
            reconstructed=''
            for j,(b,l,t,r) in enumerate(e['sensed']):
                ds=cache[e['letters'],OUTSIDE.index((l,r)),b+t[0]]
                reconstructed+=readout(ds,[tiecoin(s,j,i) for i in range(2)])
            assert reconstructed==z['records'][model][arm]
        n=correct=lift=0
        for q in questions:
            s=q['scene']; target=q['target']; a=q['choices'][model[0]+'g'][index]
            br=ep[s,a]
            assert br['initial_sha256']==ev[s]['id']
            n+=1
            correct+=a==target
            lift+=int(br['left_success' if target=='L' else 'right_success'])
        reports[arm]=dict(exhaustive=stats, per_label=per_label,
            frozen_gemma_reader=dict(scenes=len(ev),questions=n,correct_actions=correct,successful_lifts=lift,
                action_accuracy=correct/n,lift_success=lift/n))
    return reports

def main():
    if not __debug__: raise ValueError('Use Python without -O.')
    assert len(XS)==24 and len(LABELS)==10
    sealed=json.loads((R/'sealed.json').read_text())
    locked=json.loads((R/'locked_decisions.json').read_text())
    assert sealed['arms']==ARMS and sha(R/'sealed.json')==locked['sealed']
    for k in ['events','records']:
        assert sha(R/(k+'.jsonl'))==sealed[k]
    assert sha(R/'decisions.jsonl')==locked['choices']
    ev,rec,questions=[lines(R/(k+'.jsonl'))for k in ['events','records','decisions']]
    assert len(ev)==len(rec)==320 and len(questions)==3840
    assert len({(q['scene'],q['target'],q['family'],q['template']) for q in questions})==3840
    endpoints = BASE/'panda/endpoints320.csv'
    if not endpoints.is_file(): endpoints = BASE.parent/'panda/endpoints320.csv'
    with endpoints.open() as f:
        ep={(int(r['scene']),r['action']):r for r in csv.DictReader(f)}
    assert len(ep)==640
    out=dict(primary=PRIMARY,labels=LABELS,outside=OUTSIDE,definitions={
        'table':'For each label pair and exterior context, enumerate the 4 possibilities (red cup, first cup) as abstract A/B strings. Holding all other rounds and final layout fixed, any two distinct possibilities have a distinguishing question. Neither questions nor branches enter this table.',
        'ties':'Mean counts across four equally likely (B,T) tie coins. Within a field the same coin is shared across all counterfactuals. Counts may therefore be fractional. No different random outcomes are mistaken for a response to a changed input.',
        'collision_rate':'Identical entire two-field memory for two distinct relations over 10 names x 6 exteriors x 6 unordered pairs. Current-only comparator has constant ??, no stored bits.',
        'B_or_T_edges':'Flip only the named field. Each of 120 unordered edges per field has both A and B outcomes. changed_correct means the relevant bit is correct at both ends, changed_reversed means wrong at both ends despite switching. other_changed is a spurious switch in the untouched field. other_stayed_correct is correct at both ends.',
        'outside_pairs':'Fix names and both relations. Compare 15 unordered pairs among six contexts, 600 pairs. outside_changed counts any written bit changing. This combines location, number and contents of external events.',
        'minimum_field_error_rate':'Within each name, context and fixed coin, group the four uniform relations by memory. Divide total per-bit minority counts by 480. This is a lower bound for an ideal decoder with no extra evidence about the relation and equally likely questions on either bit. It does not quantify task success.',
        'literal_field_error_rate':'Error for literal A/B fields, not re-decoded to correct sign inversions. Null for current-only. Exact record accuracy needs both fields right.',
        'frozen_gemma_reader':'Separate scene-weighted evaluation on the sealed 320 starts, 12 queries per start, Gemma v3 reader. Original deterministic per-scene and per-round tie bits, no refitting. Each start reuses two physical branches.'})
    for model in ['gemma','qwen']:
        tabs={}
        for lab in LABELS:
            p=R/('test_'+model)/(lab+'.jsonl')
            assert sha(p)==sealed['banks']['mech/results/test_'+model+'/'+lab+'.jsonl']
            records=lines(p)
            tab={r['text']:r for r in records}
            assert len(tab)==len(records) and all(''.join(r['options'][:2])==lab for r in records)
            tab['labels']=lab
            tabs[lab]=tab
        out[model]=audit_model(model,tabs,ev,rec,questions,ep)
        for a in ['raw','slot','isolate',PRIMARY,'card','card_pair','rule','current']:
            m=out[model][a]
            print(model,a,*(m['exhaustive'][k] for k in ('collisions','exact_record','T_changed_correct','T_changed_reversed','outside_changed','minimum_field_error_rate')),m['frozen_gemma_reader']['lift_success'])
    (R/'witness.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
