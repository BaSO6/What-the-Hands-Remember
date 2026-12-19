"""Frozen three-cup Panda skill; no cup pose read by the servo or planner."""
import os, csv, argparse, json, hashlib, sys, time, platform
import xml.etree.ElementTree as E
from pathlib import Path
import numpy as np
from PIL import Image
import mujoco as mj
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import CubicSpline

ROOT=Path(os.environ.get("PANDA_LAB", Path.home()/'robot_coupling_20261108'))
import importlib.util as util
ASSET=Path(util.find_spec('robosuite').origin).parent/'models/assets'
OBJ=ROOT/'vendor/LIBERO/libero/libero/assets/turbosquid_objects/porcelain_mug'
STATE=mj.mjtState.mjSTATE_INTEGRATION
DT=.001
XS={'0':-.18,'1':0.,'2':.18}
MAG=.04
X0=.46
SCALE=.76
H,W=400,640
def sh(b):
    return hashlib.sha256(b).hexdigest()
def stringify(arr):
    return ' '.join(map(str,arr))
def build():
    arms=ASSET/'robots/panda/robot.xml'
    hand=ASSET/'grippers/panda_gripper.xml'
    cup=OBJ/'porcelain_mug.xml'
    hashes={k.name:sh(k.read_bytes())for k in [arms,hand,cup]}
    assert hashes[cup.name]=='cd72828fc40d20ccd8d3fb08ae37fbc87cb9957309eb4e3d04244554491f753e'
    root=E.parse(arms).getroot()
    wrist=E.parse(hand).getroot()
    data={}
    for doc,base,label in [(root,arms.parent,'robot'),(wrist,hand.parent,'hand')]:
        for j,mesh in enumerate(doc.findall('asset/mesh')):
            f=base/mesh.get('file')
            filename=label+str(j)+f.suffix
            data[filename]=f.read_bytes()
            mesh.set('file',filename)
    root.find('asset').extend(wrist.find('asset'))
    root.find(".//body[@name='right_hand']").append(wrist.find('worldbody/body'))
    root.find('actuator').extend(wrist.find('actuator'))
    for site in root.findall('.//site'):
        site.set('rgba','0 0 0 0')
    E.SubElement(root,'compiler',angle='radian')
    E.SubElement(root,'option',timestep=str(DT),integrator='implicitfast',cone='elliptic',impratio='10',iterations='60',tolerance='1e-10')
    vis=E.SubElement(root,'visual')
    E.SubElement(vis,'global',offwidth=str(W),offheight=str(H))
    E.SubElement(vis,'headlight',ambient='.43 .43 .43',diffuse='.4 .4 .4',specular='.08 .08 .08')
    E.SubElement(vis,'quality',offsamples='4',shadowsize='2048')
    world=root.find('worldbody')
    E.SubElement(world,'light',pos='.60 -.40 1.0',dir='-.1 .3 -1',diffuse='.55 .55 .55',castshadow='true',directional='true')
    E.SubElement(world,'geom',name='table',type='box',pos='0.325 0 -0.025',size='.465 .47 .025',rgba='.47 .39 .31 1',friction='.9 .005 .0001')
    E.SubElement(world,'camera',name='front',mode='fixed',fovy='43',xyaxes='0 1 0 -.573576436 0 .819152044',pos='.7876608 0 .28943')
    shell=E.parse(cup).findall(".//body[@name='object']/geom[@group='0']")
    assert len(shell)==22
    for g in shell:
        for k in ('pos','size'):g.set(k,stringify(np.fromstring(g.get(k),sep=' ')*SCALE))
    volume=sum(np.prod(np.fromstring(g.get('size'),sep=' '))*8 for g in shell)
    for g in shell:
        g.set('density',str(.175/volume));g.set('friction','.95 .004 .0001')
        g.set('rgba','0 0 0 0')
    data['cup.msh']=(OBJ/'visual/porcelain_mug_vis.msh').read_bytes()
    E.SubElement(root.find('asset'),'mesh',name='cup_mesh',file='cup.msh',scale=stringify([SCALE]*3))
    for side in XS:
        body=E.SubElement(world,'body',name='mug'+side)
        E.SubElement(body,'freejoint',name='cup'+side)
        body.extend(shell)
        E.SubElement(body,'geom',type='mesh',group='1',mesh='cup_mesh',conaffinity='0',contype='0',mass='0',rgba='.86 .87 .84 1')
    xml=E.tostring(root,encoding='unicode')
    hashes.update({k:sh(v)for k,v in data.items()})
    hashes['assembled.xml']=sh(xml.encode())
    m=mj.MjModel.from_xml_string(xml,assets=data)
    return m,hashes

def snap(m,d):
    a=np.empty(mj.mj_stateSize(m,STATE));mj.mj_getState(m,d,a,STATE)
    return a
def restore(m,s):
    d=mj.MjData(m);mj.mj_setState(m,d,s,STATE)
    assert np.array_equal(s,snap(m,d))
    return d
def ik(m,start,targets):
    d=mj.MjData(m)
    d.qpos[:7]=start
    sid=m.site('grip_site').id
    jac=np.empty((6,m.nv))
    out=[]
    rot=np.diag([-1.,1.,-1.])
    for p in targets:
        for n in range(60):
            mj.mj_kinematics(m,d)
            mj.mj_comPos(m,d)
            mj.mj_camlight(m,d)
            mj.mj_fwdPosition(m,d)
            err=np.r_[p-d.site_xpos[sid],R.from_matrix(rot@d.site_xmat[sid].reshape(3,3).T).as_rotvec()]
            if np.linalg.norm(err)<1e-7:break
            mj.mj_jacSite(m,d,jac[:3],jac[3:],sid)
            j=jac[:,:7]
            dq=j.T@np.linalg.solve(j@j.T+np.eye(6)*1e-6,err)
            d.qpos[:7]+=dq/max(1.,np.linalg.norm(dq)/.15)
        else:raise ValueError((p,d.qpos[:7],err))
        out.append(d.qpos[:7].copy())
    return np.array(out)

HOME=[0.,-.45,0.,-2.4,0.,1.95,-.785]
def homepose(m):
    return ik(m,HOME,[[.38,0,.30]])[0]
N=2480
def recipe(m,q,side,shut=True):
    t=np.arange(0,N+1,20)*DT
    def ramp(start,duration):
        x=np.clip((t-start)/duration,0,1)
        return 10*x**3-15*x**4+6*x**5
    s=ramp(0,.53)
    pos=np.column_stack((.38+(X0-.38)*s,side*s,.30-.095*s-.152*ramp(.55,.58)+.124*ramp(1.55,.57)))
    joints=ik(m,q,pos)
    if not ((joints>m.jnt_range[:7,0]) & (joints<m.jnt_range[:7,1])).all():
        raise ValueError((joints.min(0),joints.max(0)))
    aperture=.04-(.023 if shut else 0.)*ramp(1.17,.28)
    ts=np.arange(N)*DT
    spline=CubicSpline(t,joints,axis=0)
    return np.column_stack((spline(ts),spline(ts,1),spline(ts,2),np.interp(ts,t,aperture)))

def start(m,q,seed,i):
    # Disjoint random streams for object offsets, jitter, order and miss height.
    sign,jitter,order,height=[np.random.default_rng(x) for x in np.random.SeedSequence([seed,i]).spawn(4)]
    dirs=sign.integers(2,size=3)
    d=mj.MjData(m)
    d.qpos[:9]=[*q,.04,-.04]
    d.ctrl[7:]=[.04,-.04]
    for k,y in XS.items():
        yaw=np.pi/2+jitter.uniform(-.06,.06)
        dx,dy=jitter.uniform(-.002,.002,2)
        c,s=np.cos(yaw),np.sin(yaw)
        center=np.array([X0+dx,y+dy+MAG*(2*dirs[int(k)]-1)])-SCALE*(np.array([[c,-s],[s,c]])@[.015,-.0016])
        d.joint('cup'+k).qpos[:]=[*center,.002,np.cos(yaw/2),0,0,np.sin(yaw/2)]
    mj.mj_forward(m,d);d.ctrl[:7]=d.qfrc_bias[:7];mj.mj_step(m,d,nstep=300)
    assert not d.warning.number.any() and np.max(abs(d.qvel))<.01
    return snap(m,d),list(zip(map(int,order.permutation(3)),map(int,height.permutation(3)))),dirs.tolist()
def attempt(m,q,k,h):
    # Premature closing at one of three heights, then retreat and reopen.
    t=np.arange(0,N+1,20)*DT
    def ramp(a,d):
        v=np.clip((t-a)/d,0,1)
        return 10*v**3-15*v**4+6*v**5
    s=ramp(0,.58)-ramp(1.52,.68)
    z=.30-(.30-[.136,.154,.172][h])*(ramp(.24,.61)-ramp(1.23,.63))
    joints=ik(m,q,np.c_[.38+(X0-.38)*s,XS[str(k)]*s,z])
    assert ((joints>m.jnt_range[:7,0]) & (joints<m.jnt_range[:7,1])).all()
    aperture=.04-.023*(ramp(.86,.30)-ramp(1.65,.35))
    ts=np.arange(N)*DT;spline=CubicSpline(t,joints,axis=0)
    return np.column_stack((spline(ts),spline(ts,1),spline(ts,2),np.interp(ts,t,aperture)))
def refs(m,q):
    return {**{f'a{a}':recipe(m,q,XS[str(a//2)]+MAG*(2*(a%2)-1))for a in range(6)},
            **{f'h{k}_{h}':attempt(m,q,k,h)for k in range(3)for h in range(3)}}
def setup(m):
    ids=[m.body('mug'+s).id for s in XS]
    fingers=[np.isin(m.geom_bodyid,[m.body(a).id,m.body(b).id])for a,b in [('leftfinger','finger_joint1_tip'),('rightfinger','finger_joint2_tip')]]
    lookup=np.full((m.ngeom,m.ngeom),-1,int)
    for i,c in enumerate(ids):
        for j,fgr in enumerate(fingers):
            ix=np.ix_(m.geom_bodyid==c,fgr)
            lookup[ix]=2*i+j;lookup[ix[::-1]]=2*i+j
    return ids,lookup,m.site('grip_site').id
def simulate(m,indices,state,ref,k,images=False):
    d=restore(m,state);mj.mj_forward(m,d)
    ids,lookup,sid=indices
    contact=np.empty(6);mass=np.empty((m.nv,m.nv))
    tr=np.empty((N,25));ctrl=np.empty((N,9));pics=[]
    # Nominal bowl central axis, at grasp height (m).
    offset=np.array([.015,-.0016,.058])*SCALE
    for t,r in enumerate(ref):
        mj.mj_fullM(m,mass,d.qM)
        ddq=5400*(r[:7]-d.qpos[:7])+145*(r[7:14]-d.qvel[:7])+r[14:21]
        d.ctrl[:7]=mass[:7,:7]@ddq+d.qfrc_bias[:7];d.ctrl[7:]=[r[-1],-r[-1]]
        ctrl[t]=d.ctrl
        if images and t in (0,1100,1450,2290):pics.append(snap(m,d))
        mj.mj_step(m,d)
        tr[t,:9]=d.xpos[ids].ravel();tr[t,9:12]=d.xmat[ids,8];tr[t,12:18]=0
        match=lookup[d.contact.geom1,d.contact.geom2]
        for ci in np.flatnonzero(match>=0):
            mj.mj_contactForce(m,d,int(ci),contact)
            tr[t,12+match[ci]]+=contact[0]
        tr[t,18:21]=d.site_xpos[sid];tr[t,21]=d.qpos[7]-d.qpos[8]
        tr[t,22:25]=d.xpos[ids[k]]+d.xmat[ids[k]].reshape(3,3)@offset
    assert not d.warning.number.any() and np.isfinite(tr).all()
    return tr,ctrl,snap(m,d),pics
def features(tr,k):
    delta=(tr[:,22:25]-tr[:,18:21])*1000
    dist=np.linalg.norm(delta,axis=1);t=int(dist.argmin())
    return dict(slot=int(k),signed_mm=round(float(delta[t,1]),4),distance_mm=round(float(dist[t]),4))
def metrics(tr):
    p=tr[:,:9].reshape(-1,3,3)
    delta=(p-p[0])*1000
    mx=np.linalg.norm(delta,axis=2).max(0)
    ang=np.degrees(np.arccos(np.clip(tr[:,9:12],-1,1)))
    f=tr[:,12:18].reshape(-1,3,2)
    ret=[]
    for i in range(3):
        j=[k for k in range(3) if k!=i]
        h=delta[-300:,i,2]
        tilt=ang[-300:,i].max(); bilateral=f[-300:,i].min()
        ok=h.min()>=60 and np.ptp(h)<=3 and tilt<15 and bilateral>=.2 and mx[j].max()<=2 and ang[:,j].max()<2 and f[:,j].max()<.2
        ret.append(dict(success=int(ok),lift=h.min(),tilt=tilt,force=bilateral,motion=mx[i],to_others=mx[j].max(),other_force=f[:,j].max(),max_force=f[:,i].max()))
    return ret
if __name__=='__main__':
    t=time.monotonic();m,_=build();q=homepose(m);rr=refs(m,q);idx=setup(m)
    for i in range(int(sys.argv[1])):
        init,plan,dirs=start(m,q,928830,i);s=init
        print('start',i,dirs)
        for k,h in plan:
            tr,u,s,pics=simulate(m,idx,s,rr[f'h{k}_{h}'],k)
            ms=metrics(tr);print('hist',features(tr,k),max(x['motion']for x in ms),max(x['max_force']for x in ms),int(np.any((u<m.actuator_ctrlrange[:,0])|(u>m.actuator_ctrlrange[:,1]),axis=1).sum()))
        for a in range(6):
            k=a//2
            tr,u,_,pics=simulate(m,idx,s,rr[f'a{a}'],k)
            ms=metrics(tr);print('test',i,a,int(dirs[k]==a%2),ms[k]['success'],*[round(float(x),3)for x in ms[k].values()],int(np.any((u<m.actuator_ctrlrange[:,0])|(u>m.actuator_ctrlrange[:,1]),axis=1).sum()))
        print('time',time.monotonic()-t)
