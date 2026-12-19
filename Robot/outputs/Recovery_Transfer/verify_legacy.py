"""Independent integer audit using only the Python standard library. Optional raw archive cross-check."""
from pathlib import Path
import sys,json,csv,hashlib,collections
def verify(root):
    old=json.loads((root/'predictions_cpu.json').read_text())
    rows=list(csv.DictReader(open('audit/missed31.csv')))
    assert len(old['scenes'])==96
    irows={(int(r['scene']),int(r['slot'])):r for r in rows}
    assert len(rows)==len(irows)==31
    cnt=collections.Counter()
    for i,rec in enumerate(old['scenes']):
        assert rec['scene']==i
        d=json.loads((root/'confirm/private'/f'{i:04}.json').read_text())
        assert d['i']==i
        packet=(root/'archives/shared_uniform'/f'{i:04}.bin').read_bytes()
        assert len(packet)==27254 and hashlib.sha256(packet).hexdigest()==rec['archives']['extra_trees_all_compact_inverse']['sha256']
        for k,u in enumerate(rec['predictions']['extra_trees_all_compact_inverse']):
            attempts=[m['a'] for m in d['past'] if m['k']==k]
            good=[j for j,win in enumerate(d['outcomes'][k]) if win]
            ok=u in good
            all_failed=not set(attempts).intersection(good)
            cnt['wins']+=ok
            cnt['can']+=bool(good)
            cnt['failed']+=all_failed
            cnt['can_failed']+=all_failed and bool(good)
            cnt['wins_failed']+=all_failed and ok
            if not (all_failed and good and not ok):
                assert (i,k) not in irows
                continue
            r=irows[i,k]
            assert int(r['choice'])==u and list(map(int,r['tried'].split()))==attempts
            assert list(map(int,r['successful'].split()))==good
            pos=any(j//5==u//5 for j in good)
            grip=any(j%5==u%5 for j in good)
            tag=['both_required','profile_only','position_only','either_alone'][2*pos+grip]
            assert r['repair']==tag
            cnt[tag]+=1
            cnt['slips']+=sum(m['slip'] for m in d['past'] if m['k']==k)
    assert cnt==dict(wins=159,can=200,failed=200,can_failed=112,wins_failed=81,position_only=28,profile_only=2,either_alone=1,slips=0)
    print(dict(cnt))
if __name__=='__main__':verify(Path(sys.argv[1]))
