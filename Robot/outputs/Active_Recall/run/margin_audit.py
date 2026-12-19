"""Check prediction bytes exactly. Permit the known last-place rounding of percentile bounds only."""
import csv,io,sys,os
from pathlib import Path
sys.path.insert(0,str(Path('margin').resolve()))
import score,verify
def check_csv(p,b,check):
    assert check
    if p.read_bytes()==b:return
    a=list(csv.reader(io.StringIO(p.read_text())))
    c=list(csv.reader(io.StringIO(b.decode())))
    assert len(a)==len(c)
    for x,y in zip(a,c):
        assert len(x)==len(y)
        for j,(u,v) in enumerate(zip(x,y)):
            if u!=v:
                assert a[0][j] in ['low','high'] and abs(float(u)-float(v))<=.00010001
                print('CI rounding',x[:4],u,v)
score.put=check_csv
sys.argv=['verify.py','--physics']
verify.main()
