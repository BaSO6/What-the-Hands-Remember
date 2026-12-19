"""Render the five visible states of each scene, without altering any physics state."""
import sys, json, csv, hashlib, argparse
from pathlib import Path
import numpy as np
from PIL import Image
import mujoco as mj

P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'physics'))
import cups
parser=argparse.ArgumentParser()
parser.add_argument('--asset',type=Path,default=cups.ASSET)
parser.add_argument('--out',type=Path,default=P)
args=parser.parse_args()
F=args.out/'frames';F.mkdir(parents=True,exist_ok=True)
m,_,xml=cups.build(asset=args.asset)
assert xml==json.loads((cups.HERE/'summary.json').read_text())['derived_mjcf_sha256']
d=mj.MjData(m)
r=mj.Renderer(m,height=336,width=504)
cam=mj.MjvCamera();cam.lookat[:]=[0,0,.115];cam.distance=.50;cam.azimuth=90;cam.elevation=-27
m.vis.headlight.ambient[:]=[.54,.54,.54]
m.vis.headlight.diffuse[:]=[.54,.54,.54]
colors={'r':(1,.035,.04,1),'b':(.05,.25,1.,1),'g':(.04,1.,.23,1)}
def picture(icons):
    r.update_scene(d,camera=cam)
    for side,c in icons.items():
        geom=r.scene.geoms[r.scene.ngeom]
        mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_SPHERE,np.array([.021]*3),
           np.array([cups.XS[side],0,.158]),np.eye(3).flatten(),np.array(colors[c],np.float32))
        geom.emission=.56
        r.scene.ngeom+=1
    return r.render().copy()
src=list(csv.DictReader((cups.HERE/'branches.csv').open()))
images={};histories=[]
for i,x in enumerate(np.load(cups.HERE/'initial_states.npy')):
    digest=cups.sha(x.tobytes())
    assert {row['initial_sha256']for row in src if int(row['scene'])==i}=={digest}
    mj.mj_setState(m,d,x,cups.STATE)
    mj.mj_forward(m,d)
    before=cups.snapshot(m,d)
    for tag,light in [('empty',{}),('rb',{'L':'r','R':'b'}),('br',{'L':'b','R':'r'}),('gl',{'L':'g'}),('gr',{'R':'g'})]:
        rgb=picture(light)
        key=hashlib.sha256(rgb.tobytes()).hexdigest()
        Image.fromarray(rgb).save(F/(key+'.png'))
        images[i,tag]=key
    for red,order in [('L','L'),('L','R'),('R','L'),('R','R')]:
        # Both scans are present; the order is the only way to tell which was first.
        names=['empty','rb' if red=='L' else 'br','empty','g'+order.lower(),'empty','gr' if order=='L' else 'gl','empty']
        ids=[images[i,n] for n in names]
        h=hashlib.sha256(''.join(ids).encode('ascii')).hexdigest()
        histories.append(dict(id=h,scene=i,state_sha=digest,frames=ids,red=red,first=order))
    assert np.array_equal(before,cups.snapshot(m,d))
assert len({h['id'] for h in histories})==len(histories)==48
(args.out/'history_keys.json').write_text(json.dumps(histories,indent=2)+'\n')
print('Rendered',len(set(images.values())),'RGB frames for',len(histories),'sequences. The history keys are scorer-only.')
