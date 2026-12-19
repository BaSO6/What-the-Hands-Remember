"""A hand-coded reader/writer for the eight-round development protocol.
This is an interface test and a constructive example, not a learned system.
The writer receives pixels only, the reader receives only the message and prompt.
The manual syntax, detector and grammar are shared side information.
"""
from protocol import writing, reading, score, load, emit, phrases, PILOT
from panel import pixels, inv
import numpy as np
from PIL import Image
import tempfile, re, json, csv, hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
def encode(rounds):
    code=''.join(pixels(frames) for frames in rounds)
    assert len(code)==16
    return code
def decode(prompt):
    z,j,q=re.search(r'past record: \[([LR]+)\]\. In round (\d+), (.+) Output only L',prompt).groups()
    for f,alts in [('B',['red','blue']),('T',['first','second'])]:
        for k,v in enumerate(alts):
            if q[0].upper()+q[1:] in phrases(f,v):
                a=z[2*(int(j)-1)+int(f=='T')]
                return inv(a) if k else a
    raise ValueError(q)
def main():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'test';writing(p)
        cache={}
        for f in (PILOT/'frames').glob('*.png'):
            im=np.array(Image.open(f).convert('RGB'))
            assert hashlib.sha256(im.tobytes()).hexdigest()==f.stem
            cache[f.stem]=im
        w=load(p/'writer_inputs.jsonl')
        out=[dict(id=r['id'],output=encode([[cache[k] for k in frames]for frames in r['rounds']]))for r in w]
        emit(p/'writer_outputs.jsonl',out)
        reading(p)
        req=load(p/'reader_inputs.jsonl')
        emit(p/'reader_outputs.jsonl',[dict(id=r['id'],output=decode(r['prompt']))for r in req])
        score(p)
        results=[]
        for b in ('branches','no_torsion','open_gripper'):
            with (p/(b+'.csv')).open() as fp:rows=list(csv.DictReader(fp))
            for arm in ['short','long']:
                sub=[x for x in rows if x['arm']==arm]
                assert len(sub)==144 and all(x['correct']=='1' for x in sub)
                results.append(dict(condition=b,arm=arm,cap=16 if arm=='short' else 128,used=16,scenes=len(w)//2,
                     reads=len(sub),correct=sum(int(x['correct'])for x in sub),success=sum(int(x['success'])for x in sub),
                     D=json.loads((p/(b+'_paired.json')).read_text())[arm]))
        with (HERE/'code_control.csv').open('w',newline='')as fp:
            wt=csv.DictWriter(fp,fieldnames=list(results[0]));wt.writeheader();wt.writerows(results)
        print('PASS. Eight rounds, fixed code and fixed grammar. No model.')
if __name__=='__main__':main()
