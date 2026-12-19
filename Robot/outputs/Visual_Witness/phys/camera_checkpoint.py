"""Independent consistency check before camera rendering. Never feed these values into the policy."""
from pathlib import Path
import json,numpy as np
from tri import build,restore,mj
from run import centers,BASE_Y
from combine import parts,sha,get
def verify():
    y=np.load('sensors.npy')
    m,assets=build()
    assert assets==get(parts()[0]/'private/meta.json')['assets']
    drift=0.;visible=0
    for i in range(256):
        x=parts()[i%24]/'private'/f'c{i}.npz'
        assert sha(x)==get(x.parent.parent/'worlds.lock')[str(x)]
        with np.load(x) as ar:
            points=ar['centers'][:,2];starts=ar['starts']
        for j,state in reversed(list(enumerate(starts))):
            d=restore(m,state)
            mj.mj_forward(m,d)
            p=centers(d)
            delta=abs(p-points[j]).max()
            drift=max(drift,float(delta))
            assert delta<1e-10 and np.array_equal((p[:,1]-BASE_Y)>0,y[i,j]>0)
            visible+=1
    print('Restored worlds',visible,'maximum center mismatch in mm',drift*1000)
if __name__=='__main__':verify()
