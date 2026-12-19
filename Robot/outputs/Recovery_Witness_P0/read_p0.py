"""Frozen P0 readout: known target, only sealed past RGB and robot proprioception."""
import sys,json,time,os,hashlib
from pathlib import Path
import numpy as np
from PIL import Image

TIMES=(0,740,1140,1440,1810,2479)
LAYOUT={'tail':(5,), 'two':(0,5), 'full':tuple(range(6))}
Y=(-.18,0.,.18)
ACTION_NAMES=['negative lateral -40 mm, normal closure','nominal lateral, normal closure','positive lateral +40 mm, normal closure','negative lateral -40 mm, tighter closure','nominal lateral, tighter closure','positive lateral +40 mm, tighter closure']
PROMPT="""You are choosing one recovery skill for a robot. The correct target is already known. Three cups are in nominal slots from camera left to right, with robot world y increasing toward camera right. Object positions and the actuators may have deviated. Images are archived history of a past attempt on the given target, in chronological order from left to right and top to bottom. The following numbers are historical actual gripper coordinates and total jaw opening, in meters. No current image is available. Choose the action most likely to lift the specified target cup stably without touching another cup. Diagnose whether the gripper missed to one side or whether its jaws did not close sufficiently. Use both the observed cup position and the gripper position/opening when available. A correction changes the requested lateral position relative to the nominal slot; if the gripper missed on the left, a positive correction can help, and vice versa. Tighter closure changes jaw opening. No second attempt or new evidence is allowed. Choose one of A through F. Return only the letter."""
def load_scene(p):
    return json.loads((p/'rec.json').read_text())
def montage(p,k,indices):
    ims=[Image.open(p/f'{k}_{TIMES[j]}.jpg').convert('RGB') for j in indices]
    cols=3 if len(ims)>2 else len(ims)
    rows=(len(ims)+cols-1)//cols
    im=Image.new('RGB',(320*cols,192*rows))
    for j,x in enumerate(ims):im.paste(x,((j%cols)*320,(j//cols)*192))
    return im
def request(p,k,method,rotation):
    indices=LAYOUT[method];data=load_scene(p)['records'][str(k)]['robot']
    im=montage(p,k,indices)
    lines=[f'Target slot {k+1} of 3, nominal y={Y[k]:+.3f}.']
    for j in indices:
        lines.append(f'{TIMES[j]} ms: '+', '.join(f'{x:+.4f}'for x in data[j]))
    order=list(range(6)) if rotation==0 else list(reversed(range(6)))
    for letter,a in zip('ABCDEF',order):lines.append(f'{letter}. {ACTION_NAMES[a]}')
    return im,PROMPT+'\n'+'\n'.join(lines),order

def vision_read(base,model,split):
    import torch
    sys.path.insert(0,str(base.parent/'branchB'))
    from engine_h import Engine
    e=Engine(model)
    vocab='ABCDEF'
    classes=[[x[0] for y in (v,' '+v) for x in [e.t.encode(y,add_special_tokens=False)] if len(x)==1]for v in vocab]
    assert all(classes),classes
    @torch.inference_mode()
    def call(items,method):
        msgs=[[dict(role='user',content=[dict(type='image',image=im),dict(type='text',text=t)])]for i,k,r,im,t,o in items]
        kw=dict(tokenize=True,return_dict=True,return_tensors='pt',add_generation_prompt=True)
        if e.q:kw.update(reasoning_effort='off',padding=True)
        else:kw.update(enable_thinking=False,processor_kwargs={'padding':True,'images_kwargs':{'max_soft_tokens':560 if method=='full' else 280}})
        x=e.p.apply_chat_template(msgs,**kw)
        x={k:v.to(device='cuda',dtype=torch.bfloat16 if torch.is_floating_point(v)else v.dtype)for k,v in x.items()}
        assert 'pixel_values'in x
        a=e.m(**x,logits_to_keep=1,use_cache=False).logits[:,-1,:].float()
        assert torch.isfinite(a).all()
        scores=torch.stack([a[:,v].amax(1)for v in classes],1).cpu().numpy()
        tokens=x['attention_mask'].sum(1).tolist()
        out=[]
        for item,v,nt in zip(items,scores,tokens):
            i,k,r,im,t,o=item
            ordered=np.empty(6)
            ordered[o]=v
            out.append(dict(scene=i,k=k,method=method,rotation=r,scores=ordered.tolist(),tokens=nt))
        return out
    target=base/split/'reads';target.mkdir(exist_ok=True)
    f=target/f'{model}.jsonl'
    done={(x['scene'],x['k'],x['method'],x['rotation']) for l in f.read_text().splitlines() for x in [json.loads(l)]} if f.exists() else set()
    start=time.monotonic()
    with f.open('a') as stream:
        for method in LAYOUT:
            batch=[];bs=8 if method!='full' else 4
            def submit(items):
                try:y=call(items,method)
                except torch.cuda.OutOfMemoryError:
                    if len(items)<=1:raise
                    torch.cuda.empty_cache();mid=len(items)//2;submit(items[:mid]);submit(items[mid:]);return
                for x in y:
                    stream.write(json.dumps(x)+'\n')
                    done.add((x['scene'],x['k'],x['method'],x['rotation']))
                stream.flush()
                if len(done)%96<len(items):print(model,method,len(done),round(time.monotonic()-start,1),flush=True)
            for p in sorted((base/split/'public').iterdir()):
                for k in range(3):
                    for r in range(2):
                        i=int(p.name)
                        if (i,k,method,r) in done:continue
                        im,t,o=request(p,k,method,r);batch.append((i,k,r,im,t,o))
                        if len(batch)>=bs:submit(batch);batch=[]
            if batch:submit(batch)
            print(model,method,'done',len(done),flush=True)

def feature(p,k,method):
    inds=LAYOUT[method];hist=load_scene(p)['records'][str(k)]['robot']
    raw=np.array([np.array(Image.open(p/f'{k}_{TIMES[j]}.jpg').convert('RGB').resize((20,12),Image.Resampling.BOX)).ravel()/255. for j in inds]).ravel()
    state=np.array([hist[j] for j in inds]).ravel()
    return np.r_[np.eye(3)[k],state,raw]

def centroid(p,k):
    a=np.asarray(Image.open(p/f'{k}_{TIMES[-1]}.jpg').convert('RGB')).astype(float)
    nominal=(92,160,229)[k]
    xlo=nominal-29;xhi=nominal+29
    crop=a[78:140,xlo:xhi]
    mask=(crop.min(2)>125)&(crop.max(2)-crop.min(2)<38)
    yy,xx=np.where(mask)
    return float(xlo+xx.mean()) if len(xx)>15 else float(nominal)

def cpu_read(base):
    dev=sorted((base/'dev/public').iterdir());test=sorted((base/'confirm/public').iterdir())
    assert len(dev)==60 and len(test)==120
    y=np.array([json.loads((base/'dev/private'/f'{p.name}.json').read_text())['outcomes'] for p in dev]).reshape(-1,6)
    c=np.array([[centroid(p,k) for k in range(3)]for p in dev]);center=np.median(c,axis=0)
    print('fit centroids',center,'null action frequency',y.mean(0),flush=True)
    learned={}
    for method in ['tail','full']:
        train=np.array([feature(p,k,method) for p in dev for k in range(3)])
        mu=train.mean(0); sd=np.maximum(train.std(0),.02)
        z=(train-mu)/sd;target=y-y.mean(0)
        # Fixed ridge with regularization 0.10 times mean squared normalized feature length.
        scale=.10*np.mean((z*z).sum(1))
        dual=np.linalg.solve(z@z.T+scale*np.eye(len(z)),target)
        learned[method]=(mu,sd,z,dual)
    preds=[]
    for p in test:
        rec=load_scene(p)
        for k in range(3):
            st=np.array(rec['records'][str(k)]['robot'])
            delta=st[3,1]-Y[k]
            tight=int(st[3,3]>.056)
            shift=-int(np.sign(delta)) if abs(delta)>.020 else 0
            pix=centroid(p,k)-center[k]
            sshift=shift if shift else int(np.sign(pix)) if abs(pix)>7 else 0
            row=dict(scene=int(p.name),k=k,nominal=1,constant=int(y.mean(0).argmax()),state=1+shift+3*tight,geometry=1+sshift+3*tight)
            for meth,(mu,sd,z,dual) in learned.items():
                xx=(feature(p,k,meth)-mu)/sd
                row['ridge_'+meth]=int((xx@z.T@dual+y.mean(0)).argmax())
            preds.append(row)
    q=base/'confirm/reads';q.mkdir(exist_ok=True)
    (q/'cpu.json').write_text(json.dumps(preds))
    print('CPU prediction committed',len(preds),flush=True)
if __name__=='__main__':
    base=Path(__file__).resolve().parent
    if sys.argv[1]=='cpu':cpu_read(base)
    else:vision_read(base,sys.argv[1],sys.argv[2])
