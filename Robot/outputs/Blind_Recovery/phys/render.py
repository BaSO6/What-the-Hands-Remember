"""Render the saved calibration scene, using a wider front view than in the original lab."""
from tri import *
m,_=build()
cid=m.camera('front').id
m.cam_pos[cid]=[.98,0,.45]
m.cam_fovy[cid]=43
renderer=mj.Renderer(m,H,W)
def show(state,name):
    d=restore(m,state)
    mj.mj_forward(m,d)
    renderer.update_scene(d,camera='front')
    img=renderer.render().copy()
    Image.fromarray(img).save(dest/(name+'.png'))
src=Path('dev/part0/private');dest=Path('render');dest.mkdir(exist_ok=True)
p=np.load(src/'history_pics.npy')
show(p[0],'before')
for j in range(3):show(p[2*j+1],f'miss{j}')
for a in range(6):
    v=np.load(src/f'action_{a}_pics.npy')
    show(v[2],f'close{a}')
    show(v[3],f'lift{a}')
