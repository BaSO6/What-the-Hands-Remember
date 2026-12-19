"""Create portable arrays from the audited 16-packet census. Requires original checkout."""
from pathlib import Path
import numpy as np,hashlib
from menu import generate,cost
root=Path(__file__).resolve().parent
a=dict(np.load('outputs/Probability_Study/data/evidence.npz'))
b=dict(np.load('outputs/Probability_Study/data/swaps.npz'))
records=[]
for i,name in enumerate(a['name']):
    n=int(a['n'][i])
    folder=Path('work/revision4/runs')/name
    y=np.load(folder/'tree.npz')
    packet=np.load(folder/'packets.npz')
    maps=generate(a['policies'][i,3,:64*n],b['maps'][i,0,:64*n],i)
    assert np.array_equal(maps,packet['maps'])
    assert y['name']==name and np.array_equal(y['T'],a['T'][i])
    assert np.all(maps[:,:32*n]>=1)
    c=cost[maps].sum(1)+119296
    assert np.ptp(c)==0 and c.max()<=16384+4096*n
    for j in range(16):
        buf=(folder/('%02d.bin'%j)).read_bytes()
        assert len(buf)==16384+4096*n and hashlib.sha256(buf).hexdigest()==packet['sha'][j]
        assert np.array_equal(np.frombuffer(buf,'uint8',64*n,119296),maps[j])
    assert packet['sha'][0]==a['sha'][i,3] and packet['sha'][15]==b['sha'][i,0]
    np.testing.assert_allclose(y['cond'][0],a['cond'][i,4,3],rtol=1e-12,atol=1e-14)
    np.testing.assert_allclose(y['cond'][15],b['cond'][i,0,3],rtol=1e-12,atol=1e-14)
    records.append(dict(name=name,greedy=y['greedy'],sha=packet['sha'],cond=y['cond']))
assert len(records)==72
np.savez_compressed(root/'census.npz',**{k:np.stack([r[k] for r in records]) for k in records[0]})
print('Verified all 1152 packet files, 144 endpoint hashes and predictions.')
