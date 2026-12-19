import sys
sys.path.insert(0,'../../work/g10/final/sim')
from initial import *
from camera import Camera
for task in (0,1,4,7):
 row=dict(next(r for r in rows().values() if r['task']==task))
 row.pop('initial_sha');row.pop('initial')
 env=start(row); warm(env)
 cam=Camera(env); _,pix=cam.capture(env)
 m=env.sim.model._model;d=env.sim.data._data
 print(row['bddl'],env.env.objects_dict.keys())
 cam.renderer.enable_segmentation_rendering();seg=cam.renderer.render().copy()[:,::-1]
 print(seg.shape,seg.max(axis=(0,1)),m.ngeom)
 for i in range(m.nbody):
    b=m.body(i)
    if i and not b.name.startswith(('robot','gripper','arena','table','mount')):
        print(i,b.name, d.xpos[i].round(3),b.jntadr, (m.geom_bodyid[np.clip(seg[:,:,0],0,m.ngeom-1)]==i).sum())
 del cam
 env.close()
