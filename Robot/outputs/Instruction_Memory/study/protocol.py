"""Offline two-stage interface. Supplied inputs are development data, not an evaluation set.
Generate neutral, query-free writer inputs. Only after messages are fixed, create reader
inputs and scoring keys. Never send keys or paths to a model. Standard library only.
"""
import csv, json, hashlib, itertools, random, sys, pathlib, argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pilot'))
import metric,diagnostic
ROOT=Path(__file__).resolve().parents[1]; PILOT=ROOT/'pilot'
ARMS={'short':16,'long':128}
def tokens(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()[:24]
def load(f):return [json.loads(line)for line in f.read_text().splitlines() if line.strip()]
def emit(f,rows):f.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
def assoc(f,expected):
    rows=load(f);d={r['id']:r['output']for r in rows}
    if len(rows)!=len(expected) or set(d)!=set(expected) or not all(isinstance(y,str)for y in d.values()):raise ValueError('IDs, row counts or outputs do not match')
    return d
def writing(folder):
    folder.mkdir(exist_ok=False,parents=True)
    keys=json.loads((PILOT/'history_keys.json').read_text())
    rng=random.Random(20261218); rows=[];truth=[]
    for scene in sorted({r['scene'] for r in keys}):
        panel=[r for r in keys if r['scene']==scene]
        # Draw with replacement. The same scene is a single independent physical cluster.
        seq=[rng.choice(panel)for _ in range(8)]
        assert all(r['state_sha']==seq[0]['state_sha']for r in seq)
        hist=tokens([r['id']for r in seq])
        for arm,n in ARMS.items():
            job=tokens([hist,arm])
            text=('Watch eight rounds in order. Round numbers start at 1. In each round a red and a blue light mark two different cups. '
              'Green flashes scan the cups one at a time. Afterward a user may ask about any round. '
              'Write a memory for a fresh copy of yourself. Use at most '+str(n)+' printable ASCII bytes. Return just your memory.')
            rows.append(dict(id=job,prompt=text,rounds=[r['frames'] for r in seq]))
            truth.append(dict(id=job,arm=arm,scene=scene,history=hist,seq=seq))
    rng.shuffle(rows)
    emit(folder/'writer_inputs.jsonl',rows);emit(folder/'private_writer_keys.jsonl',truth)
def phrases(f,v):
    other={'red':'blue','blue':'red','first':'second','second':'first'}[v]
    if f=='B':
        return [f'Pick up the cup that the {v} light marked.',f'Lift the {v}-marked cup and leave the {other}-marked one alone.',f'Leave the cup marked {other} in place. Lift the other cup.']
    return [f'Pick up the cup that the green light scanned {v}.',f'Lift the cup scanned {v} and leave the one scanned {other} alone.',f'Leave the cup scanned {other} in place. Lift the other cup.']
def reading(folder):
    truth=load(folder/'private_writer_keys.jsonl')
    messages=assoc(folder/'writer_outputs.jsonl',[r['id']for r in truth])
    sealed=[];blob=b''
    for k in truth:
        n=ARMS[k['arm']];s=messages[k['id']]
        bad=any(not (32<=ord(c)<=126) for c in s) or len(s)>n or not s.strip()
        u=(b'' if bad else s.encode('ascii')).ljust(n,b' ')
        sealed.append(dict(id=k['id'],offset=len(blob),bytes=n,invalid=bad,sha256=hashlib.sha256(u).hexdigest()))
        blob+=u
    (folder/'memory.bin').write_bytes(blob)
    emit(folder/'seal.jsonl',sealed)
    # Only now choose the query round, balanced in blocks across physical scenes.
    rng=random.Random(801417); rounds={}; jobs=[];keys=[]
    order=list(range(8));rng.shuffle(order)
    for r,w in zip(truth,sealed):
        if r['history'] not in rounds:rounds[r['history']]=order[len(rounds)%8]
        j=rounds[r['history']];z=r['seq'][j]
        message=blob[w['offset']:w['offset']+w['bytes']].decode('ascii').rstrip()
        for target in 'LR':
            for f,v in [('B','red' if z['red']==target else 'blue'),('T','first' if z['first']==target else 'second')]:
                for i,q in enumerate(phrases(f,v)):
                    uid=tokens([r['id'],target,f,i])
                    prompt=('Two cups were marked by red and blue lights and scanned one at a time with green flashes in each of eight rounds. '
                         'Use this past record: ['+message+']. In round '+str(j+1)+', '+q[0].lower()+q[1:]+' Output only L for the left cup or R for the right cup.')
                    jobs.append(dict(id=uid,current=z['frames'][-1],prompt=prompt))
                    keys.append(dict(id=uid,scene=r['scene'],history=r['history'],round=j+1,arm=r['arm'],family=f,template=i,
                                     target=target,state=z['state_sha'],writer_invalid=int(w['invalid'])))
    rng.shuffle(jobs)
    emit(folder/'reader_inputs.jsonl',jobs);emit(folder/'private_reader_keys.jsonl',keys)
def score(folder):
    keys=load(folder/'private_reader_keys.jsonl')
    preds=assoc(folder/'reader_outputs.jsonl',[r['id']for r in keys])
    for suffix in ['branches','no_torsion','open_gripper']:
        with (ROOT/'physics'/(suffix+'.csv')).open() as fp:
            outcome={(r['initial_sha256'],r['action']):r for r in csv.DictReader(fp)}
        scored=[]
        for z in keys:
            a=preds[z['id']].strip()
            ok=a in ('L','R') and not z['writer_invalid']
            y=int(outcome[z['state'],a]['left_success' if z['target']=='L' else 'right_success']) if ok else 0
            scored.append(dict(**z,reader_invalid=int(a not in ('L','R')),action=a if ok else 'invalid',success=y,correct=int(ok and a==z['target'])))
        f=folder/(suffix+'.csv')
        with f.open('w',newline='')as out:
            w=csv.DictWriter(out,fieldnames=scored[0]);w.writeheader();w.writerows(scored)
        metric.analyze(f)
        diagnostic.report(scored,folder/(suffix+'_diagnostic.json'))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['write','read','score']);parser.add_argument('directory',type=pathlib.Path)
    a=parser.parse_args();{'write':writing,'read':reading,'score':score}[a.stage](a.directory)
