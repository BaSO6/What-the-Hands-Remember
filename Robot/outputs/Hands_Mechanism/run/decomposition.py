"""Partition paired lift differences by the evidence the reader actually selected, and by gold instruction family."""
from pathlib import Path
import json, csv,collections
root=Path(__file__).resolve().parents[1]
out=[]
for stage,n in [('results',320),('rep',288)]:
    folder=root/stage
    names=json.load((folder/'sealed.json').open())['arms']
    y={(int(x['scene']),x['action']):[int(x['left_success']),int(x['right_success'])]for x in csv.DictReader((root/f'panda/endpoints{n}.csv').open())}
    data=list(map(json.loads,(folder/'decisions.jsonl').read_text().splitlines()))
    stats=json.load((folder/'metrics.json').open())
    for p in ('gg','qg','qq','gnew','qnew'):
        for a,b in [('slot','raw'),('card','slot'),('card_pair','card'),('card_pair','slot'),('isolate_pair','slot')]:
            cells=collections.defaultdict(collections.Counter)
            for r in data:
                f='BT'[r['sel'][p[1:]]//2];g=r['family']
                j='LR'.index(r['target'])
                v,w=[y[r['scene'],r['choices'][p][names.index(m)]][j]for m in [a,b]]
                for key in [('used',f),('asked',g),('joint',f+'_'+g)]:
                    cells[key].update(count=1,base=w,new=v,net=v-w,saved=int(v>w),lost=int(v<w))
            for mode in ('used','asked','joint'):
                assert sum(v['net'] for (k,f),v in cells.items() if k==mode)==stats['panels'][p]['rates'][a]['lifted']-stats['panels'][p]['rates'][b]['lifted']
            out.extend(dict(stage=stage,panel=p,contrast=a+'-'+b,kind=k,field=f,**v,points=v['net']/len(data)*100)for (k,f),v in cells.items())
with (root/'results/field_contributions.csv').open('w',newline='')as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
