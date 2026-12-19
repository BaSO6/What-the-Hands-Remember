"""Audit floating-point cross-platform differences, retaining original tables unchanged."""
import csv,json,sys,math
from pathlib import Path
def compare(a,b):
    if a==b:return 0.
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        return max(compare(v,b[k])for k,v in a.items())
    if isinstance(a,list):
        assert len(a)==len(b)
        return max(compare(u,v)for u,v in zip(a,b))
    return abs(float(a)-float(b))
def audit():
    for a,b in [('results/score.json','score.json'),('extension/report.json','extension.json')]:
        err=compare(json.loads(Path(a).read_text()),json.loads((Path('logs/cpu')/b).read_text()))
        assert err<1e-10
        print(a,err)
    x=list(csv.reader(open('margin/physical.csv')))
    y=list(csv.reader(open('logs/cpu/physical.csv')))
    assert len(x)==len(y)
    for a,b in zip(x,y):
        for j,(u,v) in enumerate(zip(a,b,strict=True)):
            if u!=v:
                assert x[0][j]in ('high','low') and abs(float(u)-float(v))<=.000101
                print('Margin CI rounding',a[:4],x[0][j],u,v)
if __name__=='__main__':audit()
