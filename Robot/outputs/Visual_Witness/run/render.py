"""Render each of the possible physical branches, without exporting pose observables."""
import time,sys,hashlib
from rgb import *
from PIL import Image
import io
def camera_params(scene,idx):
    # Scene-level optics and shared carriage offset. Never supplied to the online policy.
    r=np.random.default_rng([192712,scene,idx])
    if scene<64: bound=(.036,.044)
    else: bound=(.027,.053)
    if idx==0:return r.uniform(-.003,.003)
    return (1 if idx==1 else -1)*r.uniform(*bound)
def render(worker,workers):
    t=time.monotonic();cam=setup()
    cam[0].vis.quality.shadowsize=512
    root=Path('rgb');root.mkdir(exist_ok=True)
    for i in range(worker,256,workers):
        states0=states(i)
        assert len(states0)==8
        p=root/('%03d'%i);p.mkdir(exist_ok=True)
        rng=np.random.default_rng([44107,i])
        m=cam[0]
        m.vis.headlight.ambient[:]=rng.uniform(.31,.53)
        m.vis.headlight.diffuse[:]=rng.uniform(.26,.50)
        m.light_diffuse[:]=rng.uniform(.31,.59)
        m.geom_rgba[m.geom('table').id,:3]=np.array([.47,.39,.31])*rng.uniform(.86,1.08)
        for k,x in enumerate(states0):
            for v in range(6):
                for c in (range(1)if v<3 else (1,2,0)):
                    f=p/('%d_%d_%d.jpg'%(k,v,c))
                    if f.exists():continue
                    im=frame(cam,x,v,camera_params(i,c))
                    file=io.BytesIO();Image.fromarray(im).save(file,format='JPEG',quality=88,subsampling=0)
                    f.write_bytes(file.getvalue())
        print(i,round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':render(*map(int,sys.argv[1:]))
