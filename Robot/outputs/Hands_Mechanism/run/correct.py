"""Four teacher-free candidate scores per round, frozen mapping. Only model scores enter the decision.
Example offline: python3 -B run/correct.py --model gemma --names CM --red M --scan 'CC|CM|MMC'
For a new backend, pass a function returning A-vs-B margins for the supplied texts in order.
"""
from pathlib import Path
import argparse,json
from format_m import flip,prompt,margin
from design import sign,tiecoin
def correct(names,red,scan,scorer,scene=0,round_index=0):
    if len(names)!=2 or len(set(names))!=2 or red not in names or scan.count('|')!=2 or set(scan)-set(names+'|'):
        raise ValueError('A pair of identifiers and two white boundaries are required')
    w=(red,*scan.split('|'))
    if len(w[2])!=2 or set(w[2])!=set(names):
        raise ValueError('Each identifier must occur once in the window')
    sig=tuple(x.translate(str.maketrans(names,'AB'))for x in w)
    prompts=[prompt(flip(sig,mask),f,names,'card')for f,delta in [('b',2),('t',1)]for mask in [0,delta]]
    d=list(scorer(prompts))
    if len(d)!=4:raise ValueError('Expected four scores')
    ds=[(d[i]-d[i+1])/2 for i in [0,2]]
    bits=[sign(x,tiecoin(scene,round_index,i))for i,x in enumerate(ds)]
    return dict(order_of_calls=['mark','flipped mark','first','reversed window'],prompts=prompts,
        margins=d,contrast=ds,stored=''.join(bits),display=''.join(names['AB'.index(x)] for x in bits))
def bank(model,names):
    root=Path(__file__).resolve().parents[1]
    if names=='AB':path=root/'results'/f'probe_{model}.jsonl'
    else:
        files=[root/q/('test_'+model)/(names+'.jsonl') for q in ['results','rep']]
        path=next(p for p in files if p.exists())
    responses={v['text']:margin(v) for v in map(json.loads,path.read_text().splitlines())}
    return lambda texts:[responses[t]for t in texts]
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--model',choices=['gemma','qwen'],default='gemma')
    a.add_argument('--names',default='AB');a.add_argument('--red',default='B')
    a.add_argument('--scan',default='BB|AB|BAAB')
    opt=a.parse_args()
    print(json.dumps(correct(opt.names,opt.red,opt.scan,bank(opt.model,opt.names)),indent=2))
