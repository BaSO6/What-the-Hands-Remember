"""Bundle the 800 complete ten-episode records, provenance, and CPU audit scripts."""
from pathlib import Path
from pack_more import pack, base
from focus_diagnose import raw
import hashlib
def sources():
    for f in ['summary.py','paired_dev.py','pub.py','scenes.py','codec.py',
              'next/fast_joint.py','next/local_packet.py','next/improve.py','next/joint.py','next/wide_local.py']:
        yield Path(f)
    for name in ['stats.py','choose.py','plan.json','start_plan.json','ordered.py','scene.py','closed.py',
                 'closed_public.py','equal.py','fast_wide.py','fast_nuq3.py','tile.py','tile_gate.py','tile_test.py',
                 'rate.py','pack_more.py','recover_roll.py','recover_sync.sh','focus.json','plus.json','corr.json',
                 'focus_archive/ready','focus_archive/hw.sha','focus_archive/hw.time','focus_archive/transfer/manifest',
                 'focus_archive/transfer/parity','focus_archive/cross_before.csv','zarchive/saved.sha',
                 'records/inputs.sha','records/arms.sha','records/base.sha','records/plus_exec.sha','records/plus_calc.sha',
                 'tile_cache/rules.json','tile_cache/10.npz','recover/verify.log']:
        yield base/name
    for pattern in ['focus*.py','focus*.sh','plus*.py','plus*.sh','corr*.py','corr*.sh','recover/*.sha',
                    'recover/before*.py','corr_cache/*.sha','focus_archive/check*.log','tile_cache/freeze.sha','tile_cache/weights.sha']:
        yield from base.glob(pattern)

if __name__=='__main__':
    files=raw()
    other=list(sources())
    assert all(f.is_file() for f in other)
    assert len(files)==800
    orig=base/'zarchive/corr/closed/10_9_0_Correct3.json'
    assert orig.read_bytes()==(base/'recover'/orig.name).read_bytes()
    evidence=[]
    for i in (0,1):
        lines=[r for r in (base/f'recover/g{i}.log').read_text().splitlines() if r.startswith(('MATCH ','checked ','packet verified '))]
        assert sum(r.startswith('MATCH ') for r in lines)==1
        evidence.extend(f'g{i} '+r for r in lines)
    assert sum(' checked ' in line for line in evidence)==4
    log=base/'recover/checks.txt'
    log.write_text('\n'.join(evidence)+'\n')
    pack('closed_raw',files+other+[log])
