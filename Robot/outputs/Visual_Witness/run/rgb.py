"""RGB views from fixed optical configurations. No simulator state is sent to the detector."""
from pathlib import Path
import numpy as np,sys
sys.path.insert(0,'phys')
import tri
import mujoco as mj
from PIL import Image
W,H=288,144
def setup():
    m,assets=tri.build()
    cid=m.camera('front').id
    # Oblique views keep the wrist above the table outside of the inspection band.
    m.cam_quat[cid]=np.roll(tri.R.from_euler("ZX",[90,43],degrees=True).as_quat(),1)
    r=mj.Renderer(m,height=H,width=W)
    r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
    return m,cid,r
def frame(cam,st,v,shift):
    m,cid,r=cam
    width=(.17,.17,.17,.383,.383,.61)[v]
    ctr=(-.18,0.,.18,-.09,.09,0.)[v]+(shift if v>=3 else 0.)
    m.cam_pos[cid]=[.46+.68*np.sin(np.radians(43)),ctr,.076+.68*np.cos(np.radians(43))]
    m.cam_fovy[cid]=2*np.arctan(.5*width*H/W/.68)*180/np.pi
    d=tri.restore(m,st);mj.mj_forward(m,d)
    r.update_scene(d,camera='front')
    r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
    return r.render().copy()
def states(i):
    return np.load('phys/data/p%02d/private/c%d.npz'%(i%24,i))['starts']
if __name__=='__main__':
    cam=setup();data=states(0);arr=[]
    for j,x in enumerate(data):
        arr.append(np.hstack([frame(cam,x,v,.040 if j<4 else -.040) for v in range(6)]))
    Image.fromarray(np.vstack(arr)).save('pilot.jpg',quality=92)
