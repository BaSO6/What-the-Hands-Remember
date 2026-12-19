"""Offline audit of the old-label (A/B) numerical and causal probes.

Only reads patch_{model}.json, numeric_{model}.jsonl and probe_{model}.jsonl.
Run with python3 -B run/patch_results.py from any directory. No model dependency.
"""
import csv, hashlib, itertools, json, math
from collections import defaultdict
from pathlib import Path
from format_m import prompt, sigs

OUT=Path(__file__).resolve().parents[1]/'results'
STYLES=('slot','clean','minimal','mask','raw','isolate','card','left','right')
SIGS=tuple(sigs())
WORDS=tuple(x[0]+x[2] for x in SIGS)
LEGAL=tuple(w for w in WORDS if w[1]!=w[2])
def mean(v):
    vals=list(v)
    assert vals
    return math.fsum(vals)/len(vals)
def margin(l):
    assert len(l)==4 and all(math.isfinite(x) for x in l)
    return max(l[::2])-max(l[1::2])
def vote(x):return 'A' if x>0 else 'B' if x<0 else '='
def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines()]
def contrasts(y):
    # Signed A-vs-B fixed-axis margins, +1=A and -1=B, orthogonal design.
    assert set(y)==set(WORDS)
    cols=['mark','first','second']
    out={}
    for i in range(4):
        for s in itertools.combinations(range(3),i):
            k='*'.join(cols[j] for j in s) if s else 'intercept'
            out[k]=mean(y[w]*math.prod(1 if w[j]=='A' else -1 for j in s) for w in WORDS)
    return dict(margins=y,coeff=out,legal=legal(y),simple_effects={
        cols[j]:{w[:j]+'_'+w[j+1:]:y[w]-y[w[:j]+'B'+w[j+1:]] for w in WORDS if w[j]=='A'}
        for j in range(3)})
def legal(y):
    assert set(y)>=set(LEGAL)
    terms={'intercept':(), 'mark':(0,), 'first_vs_reversed_order':(1,), 'mark*first_vs_reversed_order':(0,1)}
    co={k:mean(y[w]*math.prod(1 if w[j]=='A'else -1 for j in s) for w in LEGAL)for k,s in terms.items()}
    return dict(margins={w:y[w] for w in LEGAL},coeff=co,
                first_minus_reversed_given_mark={b:y[b+'AB']-y[b+'BA']for b in 'AB'},
                redA_minus_redB_given_order={seq:y['A'+seq]-y['B'+seq]for seq in ('AB','BA')})
def evaluate_probe(rows):
    table={r['text']:r for r in rows}
    assert len(table)==len(rows)
    assert set(table)=={prompt(x,f,style=s)for s in STYLES for x in SIGS for f in 'bt'}
    result={}
    for s in STYLES:
        result[s]={}
        for f in 'bt':
            rec={w:table[prompt(x,f,style=s)] for x,w in zip(SIGS,WORDS)}
            assert all(r['options']==['A','B',' A',' B']for r in rec.values())
            vals={w:margin(r['lr_logits'])for w,r in rec.items()}
            answer={w:r['output'].strip()for w,r in rec.items()}
            result[s][f]=dict(**contrasts(vals),raw=answer,unique_prompts=len({r['text']for r in rec.values()}),
                tokens_by_word={w:r['ntok'] for w,r in rec.items()},
                n_legal_correct_strict_margin=sum(vote(vals[w])==w['bt'.index(f)]for w in LEGAL),
                n_legal_ties=sum(vals[w]==0 for w in LEGAL),
                n_legal_raw_in_alphabet=sum(answer[w] in ('A','B') for w in LEGAL))
    return result
def spread(tab,keys):
    vals=[tab[k]for k in keys]
    margins=[margin(r['bf16'])for r in vals];head=[margin(r['head32'])for r in vals]
    def span(y):return max(y)-min(y)
    def flip(y):return min(y)<0<max(y)
    return dict(bf16_span=span(margins),head32_span=span(head),bf16_opposite_sign=flip(margins),
                bf16_tie=0 in margins,head32_opposite_sign=flip(head),
                bf16_range=[min(margins),max(margins)],head32_range=[min(head),max(head)],
                raw_output_changes=len({r['output'].strip()for r in vals})>1)
def evaluate_numeric(rows):
    cond=[(1,0),(4,0),(32,0),(4,4),(4,16),(4,32),(4,64)]
    subsets={'batch_only':cond[:3], 'pad_only':[k for k in cond if k[0]==4], 'all':cond}
    tabs=defaultdict(dict)
    for r in rows:
        tabs[r['style'],r['f'],r['word']][r['batch'],r['pad']]=r
    assert len(rows)==len(tabs)*len(cond)==168 and all(set(t)==set(cond)for t in tabs.values())
    by={};groups=defaultdict(list)
    for (style,f,w),v in tabs.items():
        assert len({r['n']for r in v.values()})==1
        groups[prompt(SIGS[WORDS.index(w)],f,style=style)].append((style,f,w))
        by[style+'/'+f+'/'+w]=dict(
            **{k:spread(v,ks) for k,ks in subsets.items()},
            margins={t:[margin(v[k][t])for k in cond]for t in ('bf16','head32')},
            raw=[v[k]['output']for k in cond])
    def agg(items):
        return {t:dict(n=len(items),
            **{k:sum(z[t][k]for z in items)for k in ('bf16_opposite_sign','bf16_tie','head32_opposite_sign','raw_output_changes')},
            **{pre+'max_span':max(z[t][pre+'span']for z in items)for pre in ('bf16_','head32_')})
                for t in subsets}
    dup_equal=all(all(tabs[k][u]['bf16']==tabs[g[0]][u]['bf16'] and tabs[k][u]['output']==tabs[g[0]][u]['output']
                       for u in cond for k in g)for g in groups.values())
    pairs={}
    for sty in ('slot','clean','isolate'):
        for f in 'bt':
            e={}
            for method in ('bf16','head32'):
                diffs={}
                for k in cond:
                    d=legal({w:margin(tabs[sty,f,w][k][method])for w in LEGAL})
                    for b,v in d['first_minus_reversed_given_mark' if f=='t' else 'redA_minus_redB_given_order'].items():
                        diffs.setdefault(b,[]).append(v)
                e[method]=diffs
            pairs[sty+'/'+f]=e
    return dict(settings_batch_pad=cond,paired_positive_is_expected=pairs,all_cells=agg(list(by.values())),
      n_distinct_texts=len(groups),duplicate_bf16_raw_equal=dup_equal,
      representative_per_text=agg([by['/'.join(g[0])]for g in groups.values()]) if dup_equal else None,
      head32_vs_bf16=dict(n=len(rows),opposite_nonzero=sum(margin(r['bf16'])*margin(r['head32'])<0 for r in rows),
      ties_bf16=sum(margin(r['bf16'])==0 for r in rows),max_abs_change=max(abs(margin(r['bf16'])-margin(r['head32']))for r in rows)),
      cells=by)
def stats(xs):
    xs=list(xs)
    return dict(n=len(xs),exact_zero=sum(x==0 for x in xs),mae=mean(map(abs,xs)),max_abs=max(map(abs,xs)))
def evaluate_patch(model,d,writer):
    detail={};sham=[];donor_res=[];repeat=[]
    assert set(d)=={'slot','clean','mask','isolate'}
    for sty,block in d.items():
        assert block['texts']==[prompt(x,'t',style=sty) for x in SIGS]
        ref=block['ref'];rep=block['repeat']
        assert len(ref)==len(rep)==32 and ref[:8]*4==ref
        repeat.extend(a-b for a,b in zip(ref,rep))
        assert len(block['tests'])==10
        point={};null=[];full=[]
        for r in block['tests']:
            layer=r['layer'];kind=r['kind']
            assert r['sites']==['source','last','all','bos'] and len(r['value'])==32
            assert kind in ('mark','order')
            bit=4 if kind=='mark' else 3
            tab=point.setdefault(kind,{}).setdefault(layer,{})
            for k,site in enumerate(r['sites']):
                case={}
                for i,w in enumerate(WORDS):
                    idx=8*k+i;don=idx^bit
                    base=ref[idx]; donor=ref[don];value=r['value'][idx];diff=value-base
                    bos=r['value'][24+i]-ref[24+i]
                    if site=='bos':null.append(diff)
                    if site=='all':full.append(value-donor)
                    rec=dict(model=model,style=sty,kind=kind,layer=layer,site=site,
                             receiver=w,donor=WORDS[i^bit],legal_inside=int(w in LEGAL),
                             base=base,repeat=rep[idx],donor_ref=donor,patched=value,delta=diff,
                             bos_delta=bos,delta_minus_bos=diff-bos,
                             donor_error=value-donor,before=vote(base),after=vote(value))
                    writer.writerow(rec)
                    if w in LEGAL:
                        case[w]=dict(after=value,delta=diff,minus_bos=diff-bos)
                tab[site]=case
        detail[sty]=dict(n_tokens=len(block['tokens0']),locations=block['loc'],initial_token=block['tokens0'][0],
           unpadded_reference=contrasts(dict(zip(WORDS,ref[:8]))),
           placebo=stats(null),whole_residual_minus_donor=stats(full),legal_patches=point)
        sham.extend(null);donor_res.extend(full)
    return dict(repeat_error=stats(repeat),bos_error=stats(sham),whole_residual_minus_donor=stats(donor_res),by_style=detail)
def main():
    assert __debug__
    result=dict(notes=[
      'Word ijk denotes mark i, first j, second k. AA and BB scans are independent diagnostic probes, not valid dual-cup trials.',
      'm=max(logit(A),logit(space A))-max(logit(B),logit(space B)); = is a tie. Signs do not guarantee valid free text.',
      'Three-factor coefficients are cell means of m times signed products, A=+1 and B=-1. Simple effects are A minus B. Legal four-cell first coefficient combines first and minus second.',
      'Probe comes from pooled and padded calls. The reference in patch is a separate unpadded 8-word batch repeated four times, and numeric varies the four AB/BA words only.',
      'Zero-based layer input swaps, not parameter edits. Source token for mark, both interior tokens for order. The bos site is position zero, irrespective of token name.',
      'Whole residual swaps do not necessarily exchange all computation paths. Four interventions share one forward. Nonzero placebo warns against isolating individual sites from the same batch.',
      'Head32 is only the four-token FP32 output head recalculation on the same activations. Internal activations and network weights retain original precision. Counts are diagnostic cells, not independent trials.'])
    cols='model style kind layer site receiver donor legal_inside base repeat donor_ref patched delta bos_delta delta_minus_bos donor_error before after'.split()
    with (OUT/'patch_effects.csv').open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=cols);writer.writeheader()
        for model in ('gemma','qwen'):
            files=[OUT/('patch_'+model+'.json'),OUT/('numeric_'+model+'.jsonl'),OUT/('probe_'+model+'.jsonl')]
            result[model]=dict(sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in files},
                               numeric=evaluate_numeric(lines(files[1])),probe=evaluate_probe(lines(files[2])),
                               patch=evaluate_patch(model,json.loads(files[0].read_text()),writer))
    (OUT/'patch_results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for m in ('gemma','qwen'):
        r=result[m]
        print(m,r['numeric']['all_cells'],r['numeric']['head32_vs_bf16'])
        print(m, {k:v for k,v in r['patch'].items() if k!='by_style'})
        for style in ('slot','clean','mask','isolate'):
            p=r['patch']['by_style'][style]['unpadded_reference']
            print(m,style,p['coeff'],p['legal']['first_minus_reversed_given_mark'])
if __name__=='__main__':main()
