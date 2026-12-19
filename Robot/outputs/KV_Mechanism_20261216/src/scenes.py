"""Build matched scene pairs without looking at any policy outputs."""
import sys
sys.path.insert(0,'../../work/g10/final/sim')
from initial import *
from camera import Camera
items={0:[('alphabet_soup','alphabet soup'),('butter','butter')],
       1:[('tomato_sauce','tomato sauce'),('cream_cheese','cream cheese')],
       4:[('porcelain_mug','white mug'),('white_yellow_mug','yellow mug')],
       7:[('tomato_sauce','tomato sauce'),('cream_cheese','cream cheese')]}
# Nearest sensor pixel at TF crop_and_resize output pixel centers
axis=np.rint(((np.arange(224)-111.5)*np.sqrt(.9)+112)*256/224-.5).astype(int)
def patches(mask):
 return mask.reshape(16,14,16,14).sum((1,3)).flatten()
def idx(mask,k,exclude=()):
 x=patches(mask)
 ok=[int(i) for i in np.argsort(-x,kind='stable') if x[i]>=15 and i not in exclude]
 return ok[:k]
def one(task,i,seed):
 row=dict(next(r for r in rows().values() if r['task']==task))
 for k in ['initial_sha','initial']:del row[k]
 row['seed']=int(seed);row['name']=f'pair{task}_{i:02}'
 env=start(row)
 try:
    warm(env);cam=Camera(env)
    m,d=env.sim.model._model,env.sim.data._data
    names=[a+'_1_main' for a,b in items[task]]
    ids=[m.body(x).id for x in names]
    table=m.body('living_room_table_col').id
    def observe():
        _,pix=cam.capture(env)
        cam.renderer.enable_segmentation_rendering()
        seg=cam.renderer.render().copy()[:,::-1]
        cam.renderer.disable_segmentation_rendering()
        obs=seg[axis[:,None],axis]
        return pix,np.where(obs[:,:,1]==5,m.geom_bodyid[obs[:,:,0].clip(0,m.ngeom-1)],-1)
    x,m0=observe()
    base=[idx(m0==k,2) for k in ids]
    if any(len(l)!=2 for l in base) or set(base[0])&set(base[1]):return 'base_visibility'
    choice=i%2; target=ids[choice]
    adr=int(m.jnt_qposadr[int(m.body_jntadr[target])]);q0=d.qpos.copy();s0=env.get_sim_state().copy()
    # Free joint translation in table y, no other changes or settling steps.
    rng=np.random.default_rng(seed)
    direction=int(rng.choice([-1,1]))
    for dy in [.12,.16,.10,.14,.09,.18,.20,.22,.24,.26]:
        for sign in [direction,-direction]:
            loc=q0[adr+1]+dy*sign
            if abs(loc)>.31:continue
            d.qpos[:]=q0; d.qpos[adr+1]=loc
            env.sim.forward()
            def collision(c):
                k,l=m.geom_bodyid[[c.geom1,c.geom2]]
                return target in [k,l] and all(v not in [table,2] for v in [k,l])
            if any(collision(c) for c in d.contact):continue
            # Require separation from all other movable objects in addition to MuJoCo contact check.
            if min(np.linalg.norm(d.xpos[t,:2]-d.xpos[target,:2]) for t in range(21,m.nbody) if t!=target)<.095:continue
            y,m1=observe()
            dest=idx(m1==target,2,base[choice])
            if len(dest)!=2:continue
            centers=[np.argwhere(seg==target).mean(0).tolist() for seg in (m0,m1)]
            if abs(centers[0][1]-centers[1][1])<16:continue
            rest=np.delete(q0-d.qpos,adr+1);drift=float(np.abs(rest).max());assert drift<1e-12,drift
            united=base[choice]+dest
            bg=np.flatnonzero(patches((m0==table)&(m1==table))==196)
            if len(bg)<4:continue
            # Draw controls without replacement. Background restricted to table in both frames.
            background=rng.choice(bg,4,replace=False).tolist()
            random=rng.choice(np.setdiff1d(np.arange(256),united),4,replace=False).tolist()
            row.update(drift=drift,objects=names,ids=ids,instructions=['pick up the '+x[1] for x in items[task]],
                       shift=sign*dy,choice=choice,xy=centers,table=table,base=base,target=united,
                       background=background,random=random,qpos_idx=adr+1)
            out=Path('scenes')/(row['name']+'.npz')
            np.savez_compressed(out,x=x,y=y,m0=m0,m1=m1,q0=q0,q1=d.qpos.copy(),state=s0)
            row.update(sha256=sha(out),rgb=[array_hash(a) for a in [x,y]])
            return row
    return 'no_valid_destination'
 finally:
    del cam
    env.close()
if __name__=='__main__':
 manifest=[];reject=[]
 for t in items:
    i=0
    for seed in np.random.default_rng(172021+t).choice(2**31,128,replace=False):
        row=one(t,i,int(seed))
        if isinstance(row,str):
            print('skip',t,seed,row,flush=True);reject.append([t,int(seed),row])
        else:
            manifest.append(row);print('saved',row['name'],row['shift'],row['xy'],flush=True)
            i+=1
        write(Path('scenes/manifest.json'),dict(rows=manifest,reject=reject))
        gc.collect()
        if i==16:break
    assert i==16
 assert len({s for r in manifest for s in r['rgb']})==128
