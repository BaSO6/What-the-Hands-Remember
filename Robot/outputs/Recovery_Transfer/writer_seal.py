"""Precommit every offset from historical exposure zero. Then seal each archive."""
from pathlib import Path
import csv,json,argparse
import numpy as np
from memory import read,unpack,digest
from writer_render import CODES,extract,scenarios,rebuild
from writer_policy import Writer,commands,NAMES

def existing():
    a,x=read('data/legacy.npz')
    yy=[(u,v) for u,v in zip(a,x)]
    t=json.loads(Path('twins/results/worlds.json').read_text())
    with np.load('twins/results/archives.npz') as f:
        for name,i,slot,m in scenarios()[96:]:
            yy.extend(unpack(f[t[name]['sha']].tobytes()))
    a,x=(np.array(z).astype(tp) for z,tp in zip(zip(*yy),(int,float)))
    assert len(a)==375*3
    return a,x

def proposals():
    train=read('data/dev.npz')
    labels=np.load('data/dev_y.npz')['y'].astype(float)
    a,x=existing()
    assert (x[:,:,0,8:]==x[:,0:1,0,8:]).all()
    assignments=Writer(train,labels).choose(x[:,0,0,8:10],np.sort(a,axis=1)[:,1])
    assert all(len(u)==1125 and np.isin(u,range(1,5)).all() for u in assignments.values())
    text=['world,slot,'+','.join(assignments)]
    for j,(name,i,k,m) in enumerate(scenarios()):
        for slot in range(3):
            text.append(','.join([name,str(slot),*[str(v[3*j+slot]) for v in assignments.values()]]))
    return '\n'.join(text)+'\n'

def load_plan():
    f=Path('writer/choices.csv')
    assert f.read_text()==proposals()
    rr=list(csv.DictReader(f.open()))
    return {tag:np.array([int(v[tag]) for v in rr]) for tag in NAMES}

def seal_all(raw,folder):
    opts=load_plan()
    a,x=existing()
    selected={k:commands(v).reshape(-1,3,4) for k,v in opts.items()}
    signatures={k:[] for k in opts}
    inputs={k:[] for k in opts}
    previous=[];traces=[];checkpoints=[]
    worlds=scenarios()
    for i,(name,s,t,m) in enumerate(worlds):
        r,table,images=extract(raw,name)
        assert np.array_equal(r['original'],a[3*i:3*i+3])
        original=table[np.arange(3)[:,None],r['original']]
        assert np.array_equal(original,x[3*i:3*i+3])
        previous.append(str(r['previous']));checkpoints.append(str(r['checkpoint']))
        traces.append(r['trace_hash'])
        for tag in opts:
            cmd=selected[tag][i]
            b=rebuild(cmd,table,images)
            signatures[tag].append(digest(b))
            chosen=list(unpack(b))
            for slot in range(3):
                assert chosen[slot][0].tolist()==cmd[slot].tolist()
                assert np.array_equal(chosen[slot][1],table[slot,cmd[slot]])
                inputs[tag].append(chosen[slot][1])
    folder.mkdir(exist_ok=True,parents=True)
    for tag in opts:
        np.savez_compressed(folder/(tag+'.npz'),actions=selected[tag].reshape(-1,4).astype('u1'),
            samples=np.stack(inputs[tag]),sha256=np.array(signatures[tag],'S64'))
    np.savez_compressed(folder/'trace_checks.npz',prior=np.array(previous,'S64'),
        checkpoint=np.array(checkpoints,'S64'),trace_hash=np.stack(traces),candidate_ids=CODES)
    print(len(worlds),len(worlds)*3*len(CODES),'trials',len(worlds)*len(opts),'sealed packets')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--plan',action='store_true')
    p.add_argument('--raw',type=Path,default=Path('writer/raw'))
    p.add_argument('--output',type=Path,default=Path('writer/inputs'))
    args=p.parse_args()
    if args.plan:Path('writer/choices.csv').write_text(proposals())
    else:seal_all(args.raw,args.output)
