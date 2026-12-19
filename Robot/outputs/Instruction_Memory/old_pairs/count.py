"""Historical pairs. Compare the same start under two complete controllers."""
from pathlib import Path
from collections import Counter
import csv
p=Path(__file__).resolve().parent
data={}
with (p/'frozen_states.csv').open() as fp:
    for r in csv.DictReader(fp):
        assert r['method'] not in data.setdefault(r['uid'],{})
        data[r['uid']][r['method']]=r
assert len(data)==2000
rows=[]
for suite in ['all','object','spatial','goal','10','both_match_BF16_5']:
    d=[(r['WF3'],r['Correct3']) for r in data.values() if suite=='all' or r['WF3']['suite']==suite or
       (suite=='both_match_BF16_5' and r['WF3']['first5']==r['Correct3']['first5']=='1')]
    c=Counter((a['success'],b['success'])for a,b in d)
    assert len(c)==4
    same=c['1','1'];w=c['1','0'];z=c['0','1'];n=len(d)
    rows.append(dict(scope='long' if suite=='10' else suite,n=n,both_success=same,WF3_only=w,Correct3_only=z,
      both_failed=c['0','0'],WF3=(same+w)/n,Correct3=(same+z)/n,net=(z-w)/n,discordance=(z+w)/n))
with (p/'paired.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(rows[0])
