"""Counterfactual decomposition of the archived eight-flash experiment. CPU/NumPy.
This file reads only committed model outputs and physical side branches. It never
executes project code or model inference. The analysis conditions on the recorded
writer logits, language interpretation and two skills. It identifies effects of
replacing discrete fields, not internal transformer components.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
N, R, SEED = 256, 20000, 20261218
FIELDS = ('B', 'T')
PAIRS = ('AA', 'AB', 'BA', 'BB')
ARMS = ('k0', 'k1', 'k2', 'k3', 'trim', 'both', 'current')
RULES = ('archived', 'fallback_tie_B', 'fallback_tie_half', 'all_ties_half',
         'all_ties_B', 'literal_only', 'pair_literal_only')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def lines(p):
    with p.open() as f:
        for line in f:
            yield json.loads(line)


def writecsv(p, rows):
    with p.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def weights():
    # Exactly the original 20k paired draws from the 256 scenes.
    rng = np.random.default_rng(SEED)
    x = rng.choice(N, size=(R, N))
    return np.array([np.bincount(v, minlength=N) for v in x], dtype=float) / N


def effect(a, boot):
    """The leading axis is the scene. All remaining axes are nested repetitions."""
    assert a.shape[0] == N
    v = a.reshape(N, -1).mean(axis=1)
    return dict(total=float(a.sum()), n=int(a.size), mean=float(v.mean()),
                ci95=np.quantile(boot @ v, [.025, .975]).tolist())


def contrast(before, after, boot):
    b, a = np.broadcast_arrays(before, after)
    delta = a.astype(float) - b
    r = dict(before=float(b.mean()), after=float(a.mean()), delta=effect(delta, boot))
    if np.isin(delta, [-1, 0, 1]).all():
        r.update(rescued=int((delta == 1).sum()), harmed=int((delta == -1).sum()))
    return r


def load(exp):
    pos = exp / 'out/position'
    for f in ('protocol', 'pre_run', 'pre_score'):
        for line in (pos / (f + '.sha256')).read_text().splitlines():
            h, path = line.split('  ', 1)
            if path.startswith('out/position/') or path == 'out/held/gsem/language.jsonl':
                assert sha(exp / path) == h, path
    closed = json.loads((pos/'closed.json').read_text())
    assert tuple(closed['arms']) == ARMS
    mem = list(lines(pos/'memories.jsonl'))
    reads = list(lines(pos/'reads.jsonl'))
    lang = {r['question']: r for r in lines(exp/'out/held/gsem/language.jsonl') if r['version'] == 3}
    assert len(mem) == len({r['physical_id'] for r in mem}) == N
    assert len(lang) == 96 and len(reads) == N*12
    y = np.full((N, 2, 2), -1, int)
    with (exp/'panda/endpoints256.csv').open() as f:
        for r in csv.DictReader(f):
            s, d = int(r['scene']), 'LR'.index(r['action'])
            assert r['initial_sha256'] == mem[s]['physical_id'] and (y[s, d] == -1).all()
            y[s, d] = int(r['left_success']), int(r['right_success'])
    assert np.isin(y, [0, 1]).all() and y.sum(0).tolist() == [[253, 0], [0, 254]]
    question = np.full((N, 12, 4), -1, int)   # layout, target, true role, selected role
    rounds = np.full(N, -1, int)
    selected = {m: np.full((N,12,len(ARMS)), -1, int) for m in 'gq'}
    for r in reads:
        s = r['scene']
        assert r['physical_id'] == mem[s]['physical_id'] and r['current'] in ('AB','BA')
        q = lang[r['question']]
        assert (q['round'], q['select'], q['family'], q['template']) == (r['round'], r['role'], r['family'], r['template'])
        j, f, t, d = r['round']-1, FIELDS.index(q['family']), q['template'], 'LR'.index(r['target'])
        i = 6*f + 3*d + t
        assert 0 <= j < 8 and rounds[s] in (-1, j) and (question[s, i] == -1).all()
        assert q['role']//2 == f
        rounds[s] = j
        question[s,i] = 'AB'.index(r['current'][0]), d, q['role'], q['select']
        for m in 'gq':
            selected[m][s,i] = ['LR'.index(x) for x in r['actions'][m]]
    assert (question >= 0).all() and (rounds >= 0).all()
    lang_info = dict(unique_questions=len(lang), confusion_0_red_1_blue_2_first_3_second=
        [[sum(r['role']==i and r['select']==j for r in lang.values()) for j in range(4)] for i in range(4)],
        errors=[{k:r[k] for k in ['question','role','select','output']} for r in lang.values() if r['role'] != r['select']])
    return mem, y, question, rounds, selected, lang_info


def factors(pos, model):
    rows = list(lines(pos/(model+'factor')/'factor.jsonl'))
    tbl = {}
    prompts = []
    for row in rows:
        word, field = row['input'], row['version'].upper()
        assert (word, field) not in tbl and row['options'] == ['A', 'B', ' A', ' B']
        lg = row['lr_logits']
        score = [max(lg[i::2]) for i in (0,1)]
        literal = row['output'].strip()
        valid = literal in ('A','B')
        chosen = literal if valid else row['options'][np.argmax(lg)].strip()
        assert chosen == row['selected']
        item = ('AB'.index(chosen), int(valid), int(score[0]==score[1]))
        tbl[word,field] = item
        if len(word) == 15:
            prompts.append(dict(model=model, red=word[4], first=word.split('|')[1][0], field=field,
                first_token=row['output'], valid=int(valid), selected=chosen, max_A=score[0], max_B=score[1],
                B_minus_A=score[1]-score[0], prompt=row['prompt']))
    assert len(rows) == len(tbl) == 1672 and len(prompts) == 8
    return tbl, prompts


def run_model(pos, model, mem, y, question, rounds, committed, boot):
    tbl, prompts = factors(pos, model)
    enc = np.full((N, 8, 5, 2, 3), -1, int)
    gold = np.full((N, 8, 2), -1, int)
    for s, row in enumerate(mem):
        assert row['scene'] == s
        m = row['memory'][model]
        for j, full in enumerate(row['sensors']):
            trimmed = {w[:11]+'|'+w.split('|')[1]+'|' for w in full}
            assert len(trimmed) == 1 and len(full) == 4
            pair = full[0][4] + full[0].split('|')[1][0]
            assert pair == m['both'][2*j:2*j+2]
            gold[s,j] = ['AB'.index(x) for x in pair]
            for k,w in enumerate(full+list(trimmed)):
                for u,field in enumerate(FIELDS):
                    enc[s,j,k,u] = tbl[w,field]
                    assert 'AB'[enc[s,j,k,u,0]] == m[ARMS[k]][j*2+u]
    assert (enc>=0).all() and (gold>=0).all()
    idx = np.arange(N)
    z = enc[idx, rounds]
    gt = gold[idx, rounds]
    pairs = np.array(['AB'[r]+'AB'[t] for r,t in gt])
    layout, target, role, sel = question.transpose(2,0,1)
    # Each query reads exactly one of the two slots after the independent language
    # read. Hybrid memories mix the two fields from untrimmed/trimmed encodings.
    def act(bits, which):
        bit = bits[idx[:,None], :, which//2]
        return bit ^ (which%2)[:,:,None] ^ layout[:,:,None]
    def lift(a):
        return y[idx[:,None,None], a, target[:,:,None]]
    raw = z[:,:,:,0]
    base, cut = raw[:,:4,:], raw[:,4:5,:]
    assert np.all(act(gt[:,None,:], role) == target[:,:,None])
    assert np.array_equal(act(raw, sel), committed[:,:,:5])
    assert np.array_equal(act(gt[:,None,:], sel)[:,:,0], committed[:,:,5])
    assert (committed[:,:,6] == 0).all()
    data = dict(trimmed_prompts=prompts)
    data['unique_prompt_counts'] = {}
    for field in FIELDS:
        for slim in [False,True]:
            sample = [v for (w,f),v in tbl.items() if f==field and (len(w)==15)==slim]
            data['unique_prompt_counts'][field+('_trim' if slim else '_base')] = dict(
                n=len(sample),literal=sum(x[1] for x in sample),tied=sum(x[2] for x in sample),
                invalid_tied=sum((1-x[1])*x[2] for x in sample))
    data['encoding_identity_accuracy'] = {}
    for label, bits, truth in [('all_rounds',enc[:,:,:,:,0],gold), ('queried_round',raw,gt)]:
        data['encoding_identity_accuracy'][label] = {}
        for f, field in enumerate(FIELDS):
            correct = (bits[...,f] == truth[...,f,None]).astype(int)
            data['encoding_identity_accuracy'][label][field] = contrast(correct[...,:4],correct[...,4:],boot)
    b = np.stack(np.broadcast_arrays(cut[:,:,0],base[:,:,1]),axis=2)
    t = np.stack(np.broadcast_arrays(base[:,:,0],cut[:,:,1]),axis=2)
    # Check additivity item by item before ever pooling to scores.
    metrics, components = {}, {}
    for reader, which in [('actual',sel), ('oracle_semantics',role)]:
        aa = [act(bits, which) for bits in (base,b,t,cut)]
        for label, vv in [('choice', [(a==target[:,:,None]).astype(int) for a in aa]),
                          ('lift', list(map(lift, aa)))]:
            x, xb, xt, xbt = vv
            d = xbt - x
            assert np.all(xbt - xb - xt + x == 0)
            assert np.array_equal(xb - x, d*((which//2)==0)[:,:,None])
            assert np.array_equal(xt - x, d*((which//2)==1)[:,:,None])
            name = reader+'_'+label
            metrics[name] = dict(all=contrast(x, xbt, boot),B_only=contrast(x,xb,boot),T_only=contrast(x,xt,boot),
                                 interaction_nonzero=0)
            components[name] = (d, xb-x, xt-x)
    data['interventions'] = metrics
    d, db, dt = components['actual_lift']
    od, ob, ot = components['oracle_semantics_lift']
    data['actual_less_oracle_effect'] = dict(all=effect(d-od,boot), B=effect(db-ob,boot),T=effect(dt-ot,boot))
    data['by_semantic_route'] = {}
    routes = {'B_correct':(role//2==0)&(role==sel), 'T_correct':(role//2==1)&(role==sel),
              'T_read_as_B':(role//2==1)&(sel//2==0), 'T_opposite':(role//2==1)&(sel//2==1)&(role!=sel)}
    assert np.all(sum(v.astype(int) for v in routes.values())==1)
    for name, mask in routes.items():
        data['by_semantic_route'][name] = dict(questions=int(mask.sum()),
            observed=effect(d*mask[:,:,None],boot), oracle=effect(od*mask[:,:,None],boot),
            reader_modification=effect((d-od)*mask[:,:,None],boot))
    data['by_gold_red_then_first'] = {}
    for p in PAIRS:
        keep = pairs==p
        rec = dict(scenes=int(keep.sum()))
        for f, (field,change) in enumerate(zip(FIELDS,(db,dt))):
            c = (raw[keep,:,f] == gt[keep,f,None])
            rec[field] = dict(queried_identity_before=float(c[:,:4].mean()),queried_identity_after=float(c[:,4].mean()),
                net_lifts=int(change[keep].sum()), rescued=int((change[keep]==1).sum()), harmed=int((change[keep]==-1).sum()),
                contribution_to_total=effect(change*keep[:,None,None],boot))
        data['by_gold_red_then_first'][p] = rec
    # Score the very same stored logits with alternative tie rules; no resampling
    # of tokens, reranking by ground truth or change to any semantic decision.
    islit = z[idx[:,None],:,sel//2,1].astype(bool)
    tied = z[idx[:,None],:,sel//2,2].astype(bool)
    both_lit = (z[:,:,:,1].sum(2)==2)[:,None,:]
    fallback_tie = (~islit) & tied
    yraw = lift(act(raw,sel))
    yA = lift(act(np.zeros_like(raw),sel))
    yB = lift(act(np.ones_like(raw),sel))
    data['rule_sensitivity'] = {}
    for rule in RULES:
        alt = {'archived':yraw, 'fallback_tie_B':np.where(fallback_tie,yB,yraw),
               'fallback_tie_half':np.where(fallback_tie,(yA+yB)/2,yraw),
               'all_ties_half':np.where(tied,(yA+yB)/2,yraw),
               'all_ties_B':np.where(tied,yB,yraw),
               'literal_only':yraw*islit,
               'pair_literal_only':yraw*both_lit}[rule]
        rec = contrast(alt[:,:,:4],alt[:,:,4:],boot)
        rec['change_from_archived'] = effect(alt[:,:,4:]-alt[:,:,:4]-d,boot)
        data['rule_sensitivity'][rule] = rec
    data['selected_slot_exposures'] = {key:dict(full=int(a[:,:,:4].sum()),trim_once=int(a[:,:,4:].sum()))
        for key,a in [('tied',tied), ('invalid',~islit), ('invalid_tie',fallback_tie)]}
    summary = json.loads((pos.parent.parent/'position_results.json').read_text())[model]['trim_minus_mean']
    assert int(d.sum()) == summary['rescued']-summary['harmed']
    assert np.allclose(summary['ci95'], metrics['actual_lift']['all']['delta']['ci95'],rtol=0,atol=1e-12)
    rows = [dict(writer=model,scene=s,physical_id=mem[s]['physical_id'],queried_round=int(rounds[s]+1),
                 red_then_first=pairs[s],paired_questions=48,full_successes=int(yraw[s,:,:4].sum()),
                 trim_successes_times4=int(4*yraw[s,:,4].sum()),net=int(d[s].sum()),B_net=int(db[s].sum()),
                 T_net=int(dt[s].sum()),oracle_role_net=int(od[s].sum()),T_to_B_net=int(d[s][routes['T_read_as_B'][s]].sum()),
                 reversed_T_net=int(d[s][routes['T_opposite'][s]].sum())) for s in idx]
    return data, rows


def main():
    if not __debug__:
        raise RuntimeError('Do not disable assertions.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiments', type=Path, default=HERE.parent/'Instruction_Memory/hands/experiments')
    parser.add_argument('--results', type=Path, default=HERE/'results')
    arg = parser.parse_args()
    mem, y, q, rounds, selected, lang = load(arg.experiments)
    out = dict(scenes=N, paired_comparisons=N*12*4, boot_draws=R, seed=SEED, language=lang,
        conventions=[
        'Rates and differences are fractions. Intervals are paired scene bootstrap percentiles for the recorded prompt panel.',
        'Compare each of 4 placements to one deletion shared by all 4. A scene, not a question or placement, is the resampling unit.',
        'B is the red-cup field. T is the first cup between whites. Ordered keys are red then first. g and q have the same Gemma language reader.',
        'Actual reader chooses one slot before looking at the encoded pair. Interactions are identically zero only for this decoder. Shapley contribution equals the single-slot contrast.',
        'Oracle_semantics uses the intended role only for a diagnostic. Reader modification is observed minus that counterfactual.',
        'Literal_only means the single slot actually read must have a legal first token. Pair_literal_only requires both slots of that queried round. Illegal slots score zero.',
        'Fallback_tie_B and fallback_tie_half change only invalid first tokens with a tied best A/B score. Half is exact expected credit under equiprobable tie-breaking.',
        'Selected_slot_exposures count question uses, not independent generations. Full includes 4 placements. Trim_once counts one placement.',
        'These are conditional checks on one fixed policy interface. They are not evidence of internal architecture, calibration or open-domain efficacy.'])
    boot = weights()
    rows = []
    for m in 'gq':
        out[m], detail = run_model(arg.experiments/'out/position',m,mem,y,q,rounds,selected[m],boot)
        rows.extend(detail)
        print(m, {r:round(v['delta']['mean']*100,4) for r,v in out[m]['rule_sensitivity'].items()})
    arg.results.mkdir(exist_ok=True,parents=True)
    (arg.results/'attribution.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    writecsv(arg.results/'attribution_scenes.csv', rows)
    writecsv(arg.results/'trimmed_prompts.csv', [v for m in 'gq' for v in out[m]['trimmed_prompts']])


if __name__=='__main__':
    main()
