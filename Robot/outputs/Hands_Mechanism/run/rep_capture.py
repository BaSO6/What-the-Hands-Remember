"""Make label-free instrument readings from the new Panda renders; no private endpoints."""
import random,hashlib,sys,json
from pathlib import Path
from PIL import Image
from stimuli import dataset,tile,render,stable
from sense_h import _layout,_X,_lamp,current
from rep_design import LABELS,OUTSIDE
def transduce(frames):
    mark=[];chars=[]
    for im in frames:
        ids=_layout(im);lamps=''.join(_lamp(im,u)for u in _X)
        if lamps in ('br','rb'):mark.append(ids[lamps.index('r')])
        elif lamps=='ww':chars.append('|')
        elif lamps in ('g-','-g'):chars.append(ids[lamps.index('g')])
        else:raise ValueError(lamps)
    assert len(mark)==1
    left,inside,right=''.join(chars).split('|')
    return mark[0],left,inside,right
def capture(z):
    with Image.open(z['frame'])as f:im=f.convert('RGB')
    centers=[tuple(round(float(z['cal'][k+'_'+v]))for v in 'uv')for k in 'LR']
    pieces={k:tile(im,centers,z['start'],k,(118,90))for k in ['rb','br','ww','g-','-g']}
    stream=[];h=hashlib.sha256()
    for j,(b,t,_,_,shift)in enumerate(z['hist']):
        left,right=random.Random(stable(z['physical_id'],'nuisance',j)).choice(OUTSIDE)
        seq=left+'|'+('BA' if t else 'AB')+'|'+right
        light=['ww'if x=='|'else ['g-','-g']['AB'.index(x)^z['start']]for x in seq]
        light.insert(len(light) if shift else 0,['rb','br'][b^z['start']])
        imgs=[pieces[x]for x in light]
        for frame in imgs:h.update(frame.tobytes())
        stream.append(transduce(imgs))
    return dict(scene=z['scene'],id=z['physical_id'],letters=LABELS[z['scene']//24],
          sensed=stream,rgb_sha=h.hexdigest(),current=current(render(z,'current')))
if __name__=='__main__':
    states=dataset('panda/public288',288,50183)
    with open('mech/rep/events.jsonl','x')as f:
        for z in states:f.write(json.dumps(capture(z))+'\n')
