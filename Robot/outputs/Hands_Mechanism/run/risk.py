"""Risk decomposition for ideal role queries in the finite word experiment, not physical trials.
The literal reader predicts the normalized record bit for the requested slot.
"""
from pathlib import Path
from collections import defaultdict,Counter
from itertools import product
import json,csv
import design,rep_design
B=Path(__file__).resolve().parents[1]
def decompose(data,key):
    cells=defaultdict(Counter)
    for label,ext,rec,truth in data:
        for j in range(2):
            z=(rec,j) if key=='memory'else ((label,rec,j)if key=='name'else(label,ext,rec,j))
            cells[z][int(truth[j]=='A')]+=1
    total=2*len(data);var=reg=literal=err=0
    for z,c in cells.items():
        rec,j=z[-2:];n=c[0]+c[1];p=c[1]/n;pred=int(rec[j]=='A')
        var+=n*p*(1-p);reg+=n*(p-pred)**2;literal+=c[1-pred];err+=min(c[1],c[0])
    assert abs(var+reg-literal)<1e-7
    return (var/total,reg/total,literal/total,err/total)
def go():
    allrows=[]
    for name,d in [('results',design),('rep',rep_design)]:
        R=B/name
        for m in ['gemma','qwen']:
            tables={}
            for labels in d.LABELS:
                rows=map(json.loads,(R/('test_'+m)/(labels+'.jsonl')).read_text().splitlines())
                tables[labels]={r['text']:r for r in rows};tables[labels]['labels']=labels
            for a,(sty,op)in d.METHODS.items():
                data=[]
                for labels,t in tables.items():
                    for w in d.words():
                        v=[d.get(sty,f,w,op,t) for f in 'bt']
                        for coin in product([0,1],repeat=2):
                            rec=''.join(d.sign(x,b)for x,b in zip(v,coin))
                            data.append((labels,(w[1],w[3]),rec,w[0]+w[2][0]))
                for key in ['memory','name','name_outside']:
                    variance,extra,lit,bayes=decompose(data,key)
                    allrows.append(dict(stage=name,model=m,arm=a,condition=key,words=len(data)//4,
                                        conditional_variance=variance,literal_excess_mse=extra,
                                        literal_mse=lit,bayes_hard_error=bayes))
    with (B/'results/risks.csv').open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
if __name__=='__main__':go()
