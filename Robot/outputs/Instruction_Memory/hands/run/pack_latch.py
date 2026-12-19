"""Combine non-overlapping physical blocks. Public mode never opens the private trial tables."""
from pathlib import Path
import sys,csv,hashlib,json,os,shutil
base=Path('panda');parts=['latch1','latch2','latch3','latch4']
def sha(path):
    h=hashlib.sha256()
    with path.open('rb')as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):
    with p.open()as f:return list(csv.DictReader(f))
def write(p,data):
    with p.open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def public():
    out=base/'public400';out.mkdir(exist_ok=False);(out/'frames').mkdir()
    all=[];seen={x['initial_sha256']for x in read(base/'dev'/'calibration.csv')}
    seen.update(x['initial_sha256'] for x in read(base/'public800'/'calibration.csv'))
    assert len(seen)==840
    for k in parts:
        d=base/k;p=d/'public';r=json.loads((d/'READY.json').read_text())
        assert r['calibration']==sha(p/'calibration.csv')
        assert r['sealed']==sha(d/'sealed.sha256')
        for x in read(p/'calibration.csv'):
            sid=x['initial_sha256']; assert sid not in seen;seen.add(sid)
            old=int(x['scene']);new=len(all)
            im=p/'frames'/('%03d.png'%old);assert sha(im)==x['frame_sha256']
            os.link(im,out/'frames'/('%03d.png'%new))
            all.append(dict(x,scene=new,block=k,local_scene=old))
    assert len(all)==400
    write(out/'calibration.csv',all)
    (out/'sixth_flash').write_text('independently randomized trailing green outside both white signals\n')
    print(len(all),'fresh starts',sha(out/'calibration.csv'))
def open_scores():
    cal=read(base/'public400'/'calibration.csv')
    idx={(r['block'],r['local_scene']):r for r in cal}
    tab=[]
    for k in parts:
        d=base/k
        assert sha(d/'sealed.sha256')==json.loads((d/'READY.json').read_text())['sealed']
        for line in (d/'sealed.sha256').read_text().splitlines():
            h,n=line.split('  ',1);assert sha(d/n)==h
        for row in read(d/'private/run/branches.csv'):
            r=idx[k,row['scene']]
            assert row['initial_sha256']==r['initial_sha256']
            tab.append(dict(row,scene=r['scene'],block=k,local_scene=row['scene']))
    assert len(tab)==len(set((x['scene'],x['action'])for x in tab))==800
    write(base/'endpoints400.csv',tab);print(len(tab),'matched branches',sha(base/'endpoints400.csv'))
if __name__=='__main__':
    {'prepare':public,'score':open_scores}[sys.argv[1]]()
