"""Enumerate abstract design cells ONLY, not trajectories or model outputs.
Bits encode A/B for identities and left/right for positions. Layout gives the
identity at left, so side = identity XOR layout. Future test queries ask for
red/blue or the first/second of two scans between a pair of white signals.
"""
import csv,itertools
from collections import Counter,defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent
def enum():
    for start,end,red,first,pre,post in itertools.product(range(2),repeat=6):
        scans=(pre,first,1-first,post)
        for fam,alt in itertools.product('BT',range(2)):
            who=(red if fam=='B' else first)^alt
            yield dict(start=start,end=end,red=red,first=first,pre=pre,post=post,
                  mark_side=red^start,green_last=post^start,scan_bag=sum(scans),
                  question=fam+str(alt),family=fam,answer=who^end)
def main():
    rows=list(enum())
    tests=[('current_only',['end']),
           ('old_shortcut_and_current',['end','mark_side','green_last']),
           ('no_object_correspondence',['end','mark_side','green_last','first_side']),
           ('unordered_scans_with_id',['end','red','pre','post','scan_bag']),
           ('relations_and_current',['end','red','first'])]
    result=[]
    for x in rows:x['first_side']=x['first']^x['start']
    for name,features in tests:
        for fam in 'BT':
            groups=defaultdict(Counter)
            for x in rows:
                if x['family']==fam:
                    k=tuple(x[v] for v in ['question']+features)
                    groups[k][x['answer']]+=1
            n=sum(sum(c.values())for c in groups.values())
            upper=sum(max(c.values()) for c in groups.values())/n
            expected=1 if name=='relations_and_current' or (name=='unordered_scans_with_id' and fam=='B') else .5
            assert upper==expected
            result.append(dict(input=name,family=fam,design_cells=n,best_lookup_on_uniform_cells=upper))
    with (HERE/'balance.csv').open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    print('PASS. Symbolic balance checks only. No observations, no model or robot runs.')
if __name__=='__main__':main()
