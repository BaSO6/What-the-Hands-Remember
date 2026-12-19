"""Development controls only. RGB -> two ASCII fields -> one of two measured skills.
No foundation model. Optional two-stage import for new predictions (see README).
Never expose score keys, paths or message IDs to a model.
"""
import argparse,csv,hashlib,json,random,statistics
from pathlib import Path
import numpy as np
from PIL import Image
P=Path(__file__).resolve().parent
PH=P.parent/'physics'
def H(x): return hashlib.sha256(x).hexdigest()
def canon(x): return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
def table(file,rows):
    with file.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def read(f):
    with f.open() as fp:return list(csv.DictReader(fp))
def inv(x): return {'L':'R','R':'L','?':'?'}[x]
def pixels(frames):
    red=[];blue=[];green=[]
    for a in frames:
        for c,out in enumerate([red,green,blue]):
            fg=(a[:,:,c]>155) & (a[:,:,(c+1)%3]<115) & (a[:,:,(c+2)%3]<115)
            ys,xs=np.where(fg)
            if len(xs)>150:out.append('L' if xs.mean()<a.shape[1]/2 else 'R')
    if len(red)!=1 or len(blue)!=1 or blue[0]!=inv(red[0]) or sorted(green)!=['L','R']:
        raise ValueError('unrecognized visual event')
    return red[0]+green[0]
def qs():
    # These are a small controlled vocabulary; lookup is an explicit positive control.
    base=[
    ('B',0,'Pick up the cup that was marked red.'),
    ('B',1,'Pick up the cup that was marked blue.'),
    ('T',0,'Pick up the cup scanned first.'),
    ('T',1,'Pick up the cup scanned second.')]
    for i,(typ,neg,q) in enumerate(base): yield f'direct{i}',typ,neg,q
    for typ,p,q in [('B','the cup marked red','the cup marked blue'),('T','the first cup scanned','the second cup scanned')]:
        for j,(x,y) in enumerate([(p,q),(q,p)]):
            yield f'contrast{typ}{j}a',typ,j,f'Lift {x}. Leave {y} alone.'
            yield f'contrast{typ}{j}b',typ,1-j,f'Leave {x} alone. Lift {y}.'
def edit(m,arm):
    b,t=m
    return {'intact':m,'mask_B':'?'+t,'mask_T':b+'?','none':'??','swap_B':inv(b)+t,'swap_T':b+inv(t),
            'copy':m.encode('ascii').decode('ascii')}[arm]
def prepare():
    records=json.loads((P/'history_keys.json').read_text())
    images={}
    by={}
    for h in records:
        keys=h['frames']
        assert H(''.join(keys).encode())==h['id']
        for k in keys:
            if k not in images:
                img=np.asarray(Image.open(P/'frames'/(k+'.png')).convert('RGB'))
                assert H(img.tobytes())==k
                images[k]=img
        m=pixels([images[k]for k in keys])
        by[h['id']]=m
        assert len(m.encode('ascii'))==2
    assert len(by)==48
    for i in range(12):
        block=[h for h in records if h['scene']==i]
        assert len({h['frames'][-1]for h in block})==len({h['state_sha']for h in block})==1
        assert {by[h['id']] for h in block}=={'LL','LR','RL','RR'}
        for h in block:
            assert by[h['id']]==h['red']+h['first']
    return records,by
def writer(controls):
    # No instruction is used to extract the two relations.
    return [{'id':k,'message':v,'sha256':H(v.encode())}for k,v in sorted(controls.items())]
def get_written(f,controls):
    rows=read(f)
    d={r['id']:r['message']for r in rows}
    if len(d)!=len(rows) or set(d)!=set(controls) or not all(len(s)==2 and set(s)<=set('LR?') for s in d.values()):
        raise ValueError('one two-byte message per history required')
    return d
def make_requests(records,sealed):
    jobs=[];key=[]
    for r in records:
        mid=sealed[r['id']]
        for arm in ['intact','mask_B','mask_T','none','swap_B','swap_T','copy']:
            msg=edit(mid,arm)
            for qid,typ,neg,q in qs():
                job_id=H(canon([r['id'],arm,qid]))
                answer=r['red' if typ=='B' else 'first']
                if neg:answer=inv(answer)
                jobs.append(dict(id=job_id,current=r['frames'][-1],memory=msg,instruction=q))
                key.append(dict(id=job_id,scene=r['scene'],history=r['id'],arm=arm,family=typ,
                                target=answer,template=qid,physical_id=r['state_sha']))
    random.Random(1881).shuffle(jobs)
    return jobs,key
def lookup(jobs):
    dictionary={q:(typ,neg)for _,typ,neg,q in qs()}
    out={}
    for row in jobs:
        typ,neg=dictionary[row['instruction']]
        y=row['memory'][int(typ=='T')]
        if neg:y=inv(y)
        out[row['id']]=y if y!='?' else 'L'
    return out
def evaluate(key,pred,folder):
    if set(pred)!={z['id']for z in key}:raise ValueError('missing or extra answers')
    metrics=[]
    for condition in ['branches','no_torsion','open_gripper']:
        raw=read(PH/(condition+'.csv'))
        assert len(raw)==len(set((r['scene'],r['action'])for r in raw))==24
        branch={(int(z['scene']),z['action']):z for z in raw}
        detail=[]
        for k in key:
            a=pred[k['id']]
            if a not in ['L','R','invalid']:raise ValueError('L, R, invalid only')
            b=branch[k['scene'],a] if a!='invalid' else None
            if b:assert b['initial_sha256']==k['physical_id']
            y=int(b['left_success' if k['target']=='L' else 'right_success']) if b else 0
            detail.append(dict(**k,action=a,correct=int(a==k['target']),success=y))
        tab={}
        for arm in sorted({z['arm']for z in detail}):
            g=[z for z in detail if z['arm']==arm]
            for f in ['B','T','all']:
                part=[z for z in g if f=='all' or z['family']==f]
                tab[arm,f]=statistics.mean(x['success'] for x in part)
                metrics.append(dict(condition=condition,arm=arm,family=f,reads=len(part),scene_clusters=12,
                    success=tab[arm,f],choice_accuracy=statistics.mean(x['correct'] for x in part),invalid=sum(x['action']=='invalid' for x in part)))
        table(folder/(condition+'_scores.csv'),detail)
        # Equal target balance within each history. B and T refer to exactly the same target.
        contrasts=[]
        for scene in range(12):
            p=[x for x in detail if x['scene']==scene]
            def mean(a,q):return statistics.mean(x['success']for x in p if x['arm']==a and x['family']==q)
            b=mean('mask_T','B')-mean('mask_B','B')
            t=mean('mask_B','T')-mean('mask_T','T')
            contrasts.append(dict(scene=scene,B_specific=b,T_specific=t,selectivity=(b+t)/2))
        table(folder/(condition+'_selectivity.csv'),contrasts)
        print(condition,'intact',round(tab['intact','all'],5),'B only',round(tab['mask_T','all'],5),'T only',round(tab['mask_B','all'],5),
              'neither',round(tab['none','all'],5),'selectivity',round(statistics.mean(c['selectivity']for c in contrasts),5))
    table(folder/'metrics.csv',metrics)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--messages',type=Path);p.add_argument('--answers',type=Path);p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.answers and not a.messages:p.error('supply the messages used by the reader')
    if a.messages and not a.out:p.error('new predictions require their own --out')
    folder=a.out or P/'reference'
    if a.messages and folder.resolve()==(P/'reference').resolve():p.error('preserve reference')
    folder.mkdir(exist_ok=True,parents=True)
    records,controls=prepare()
    sealed=get_written(a.messages,controls) if a.messages else controls
    table(folder/'messages.csv',writer(sealed))
    prompts,key=make_requests(records,sealed)
    table(folder/'reader_requests.csv',prompts)
    if a.messages and not a.answers:
        print('Requests only, no new scores.');return
    if a.answers:
        pred=read(a.answers)
        if len(pred)!=len(prompts):raise ValueError('need exactly one response per query')
        pred={r['id']:r['action']for r in pred}
    else:pred=lookup(prompts)
    evaluate(key,pred,folder)
if __name__=='__main__':main()
