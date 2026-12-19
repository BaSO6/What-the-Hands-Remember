"""Falsification test for the fixed-position eight-round development panel.
The writer sees only the marking frame and the final scan frame. No first
scan, identity or scoring metadata are available to the writer or reader.
"""
from pathlib import Path
import csv,hashlib,tempfile
import numpy as np
from PIL import Image
from protocol import PILOT,writing,reading,load,emit,score
from code_control import decode
HERE=Path(__file__).resolve().parent

def location(rgb,c):
    mask=(rgb[:,:,c]>155)&(rgb[:,:,(c+1)%3]<115)&(rgb[:,:,(c+2)%3]<115)
    _,x=np.where(mask)
    assert x.size>150
    return 'L' if x.mean()<rgb.shape[1]/2 else 'R'

def side_only(mark,last):
    red=location(mark,0)
    last_side=location(last,1)
    # Every cup is scanned exactly once. The other side must have been first.
    return red+('L' if last_side=='R' else 'R')

def frame(k):
    a=np.array(Image.open(PILOT/'frames'/(k+'.png')).convert('RGB'))
    assert hashlib.sha256(a.tobytes()).hexdigest()==k
    return a

def run():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'data';writing(p)
        requests=load(p/'writer_inputs.jsonl')
        outputs=[]
        for r in requests:
            code=''.join(side_only(frame(f[1]),frame(f[5]))for f in r['rounds'])
            assert len(code)==16
            outputs.append(dict(id=r['id'],output=code))
        emit(p/'writer_outputs.jsonl',outputs)
        reading(p)
        raw=load(p/'reader_inputs.jsonl')
        emit(p/'reader_outputs.jsonl',[dict(id=q['id'],output=decode(q['prompt']))for q in raw])
        score(p)
        results=[]
        for branch in ['branches','no_torsion','open_gripper']:
            with (p/(branch+'.csv')).open()as f:
                data=list(csv.DictReader(f))
            for arm in ['short','long']:
                for family in ['B','T','all']:
                    x=[r for r in data if r['arm']==arm and (r['family']==family or family=='all')]
                    assert len(x)==(144 if family=='all' else 72)
                    assert all(r['correct']=='1' for r in x)
                    results.append(dict(physics=branch,arm=arm,family=family,scenes=len(set(r['scene'] for r in x)),
                         reads=len(x),chosen_correct=sum(int(r['correct'])for r in x),
                         lift_success=sum(int(r['success'])for r in x),frames_read_per_round=2,bytes_used=16))
        with (HERE/'shortcut.csv').open('w',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
        print('PASS. Rule-only location shortcut, no new trajectories or model inference.')
if __name__=='__main__':run()
