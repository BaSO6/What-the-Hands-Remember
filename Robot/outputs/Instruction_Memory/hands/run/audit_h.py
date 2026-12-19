"""Before evaluating model performance check stimulus pairing and timing, blinded to outcomes."""
from pathlib import Path
import json,sys,collections,statistics
from stimuli import *
from execute_h import *
def audit(f):
    root=Path(f);c=json.loads((root/'protocol.json').read_text())
    states=lines(root/'histories.jsonl')
    seal=json.loads((root/'seal.json').read_text())
    writes=lines(root/'writes.jsonl')
    assert seal['histories_sha256']==hashfile(root/'histories.jsonl')
    assert digest(b''.join((root/'writes.jsonl').read_bytes().splitlines(True)[:seal['n']]))==seal['writes_sha256']
    for w in writes:
        assert w['seal']==digest(w['memory'].encode('ascii').ljust(w['cap']))
        assert w['writer_invalid']==int(not valid(w['output'],w['cap'],w['cutoff']))
    reveal(states,c['query_seed'])
    wrong_first=0;first_side_rule=0;layout=collections.Counter();rds=collections.Counter();truths=collections.Counter()
    for z in states:
        k=z['round'];b,t,pre,post,_=z['hist'][k]
        layout[str(z['start'])+str(z['end'])]+=1;rds[k+1]+=1;truths[ident(b)+ident(t)]+=1
        first_side_rule+=z['start']==z['end']
        wrong_first+=int((1^z['start']^post)==(t^z['end']))
    table={};per=collections.defaultdict(list);same=0
    for r in lines(root/'reads.jsonl'):
        z=states[r['scene']]
        key=r['scene'],r['arm'],r['target'],r['family'],r['template']
        assert key not in table;table[key]=r
        assert r['question']==query(z,r['family'],r['target'],r['template'],r['arm'],c.get('hold',False))
        per[r['scene'],r['arm']].append(r)
        if r['arm'] in ('flip_B','flip_T'):
            d=r['target']
            if r['arm'][-1]==r['family']:d='LR'[1-'LR'.index(d)]
            rr=table[r['scene'],'short',d,r['family'],r['template']]
            assert rr['question']==r['question'] and rr['frame_hashes']==r['frame_hashes'];same+=1
    for (s,a),v in per.items():
        assert len(v)==12 and len({r['frame_hashes'][-1]for r in v})==1
        for d in 'LR':
            assert set((r['family'],r['template'])for r in v if r['target']==d)==set(itertools.product('BT',range(3)))
    stats={}
    for a in {w['arm']for w in writes}:
        v=[w for w in writes if w['arm']==a]
        stats[a]=dict(n=len(v),over=sum(len(w['output'])>w['cap']for w in v),cutoff=sum(w['cutoff']for w in v),invalid=sum(w['writer_invalid']for w in v),
            linebreaks=sum('\n'in w['output']for w in v),used=statistics.mean(len(w['memory'])for w in v))
    out=dict(n=len(states),answer_keys=len(table),flips_matched=same,layouts=layout,queries=rds,relations=truths,
             old_B=first_side_rule/len(states),old_T=wrong_first/len(states),writers=stats)
    save(root/'audit.json',out);print(out)
if __name__=='__main__':audit(sys.argv[1])
