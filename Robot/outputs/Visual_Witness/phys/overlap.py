"""Verify the separation of the physical scene splits against the older public checkpoint records."""
import sys, hashlib, json
from pathlib import Path
from collections import Counter
def records(p):
    return [json.loads(row)for row in p.read_text().splitlines()]
def counts(rows):
    keys=Counter()
    for r in rows:
        h=r['history']
        v=[tuple(i['slot'] for i in sorted(h,key=lambda x:abs(x[k]))) for k in ('signed_mm','distance_mm')]
        assert all(len(set(abs(i[k]) for i in h))==3 for k in ('signed_mm','distance_mm'))
        keys[v[0]==v[1]]+=1
    return dict(scenes=len(rows),identical_order=keys[True],different_order=keys[False])
def main():
    new=records(Path('public.jsonl'))
    ids={x['physical_id']for x in new}
    assert len(ids)==len(new)==256
    summary=dict(new_dev=counts(new[:64]),new_test=counts(new[64:]),prior={})
    pool=set()
    for group in ('Blind_Recovery/phys/dev','Blind_Recovery/phys','Blind_Recovery/phys/confirm','Active_Recall/phys','Active_Recall/extension/phys'):
        path=Path('../..')/group/'public.jsonl'
        old={x['physical_id']for x in records(path)}
        assert ids.isdisjoint(old)
        pool.update(old)
        summary['prior'][group]=dict(public_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),scenes=len(old),overlap=len(old&ids))
    summary['distinct_prior']=len(pool)
    p=Path('overlap.json')
    if '--export' in sys.argv:
        with p.open('x') as f:json.dump(summary,f,indent=2)
    assert json.loads(p.read_text())==summary
    print(json.dumps(summary,indent=1))
if __name__=='__main__':main()
