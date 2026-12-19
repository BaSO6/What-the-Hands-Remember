"""Read-only scan of external research directory. Call from the original workspace only."""
import json,csv,re,tarfile,zipfile,os
from pathlib import Path
from collections import Counter
import numpy as np
here=Path(__file__).resolve().parent
robot=here.parent.parent
src=robot.parent/'具身'
def table(name, rows):
    with (here/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def archive_index():
    fs=[]
    for folder,dirs,files in os.walk(src):
        dirs[:]=[n for n in dirs if n not in ('.venv','__pycache__','.git','node_modules')]
        fs.extend(Path(folder)/f for f in files if f!='.DS_Store')
    counts=Counter(p.relative_to(src).parts[0] for p in fs)
    index=[];hits=[]
    query=re.compile(r'late[-_ ]bound|delayed[-_ ](query|instruction|goal)|query[-_ ]agnostic|MOSAIC|ReWAM|后给指令|后发指令|指令到来|指令公布|延迟指令|未来指令|未知指令|后给目标',re.I)
    def eligible(f):
        return (Path(f).suffix in ('.py','.md','.tex','.mjs') and not re.search('blind|sealed|holdout|secret|credential|private|\\.venv/',str(f),re.I))
    def inspect(s,data):
        if query.search(data.decode('utf-8','ignore')):hits.append(s)
    for f in sorted(fs):
        name=str(f.relative_to(src));suffix=f.name.lower()
        if eligible(name) and f.stat().st_size<=2**21:inspect(name,f.read_bytes())
        if suffix.endswith('.zip'):
            with zipfile.ZipFile(f) as z:
                items=[x for x in z.infolist() if not x.is_dir()]
                regular=[x for x in items if eligible(x.filename) and x.file_size<=2**21]
                for x in regular:inspect(name+'!'+x.filename,z.read(x))
        elif suffix.endswith(('.tar.gz','.tar','.tgz')):
            with tarfile.open(f) as z:
                items=[x for x in z if x.isfile()]
                regular=[x for x in items if eligible(x.name) and x.size<=2**21]
                for x in regular:inspect(name+'!'+x.name,z.extractfile(x).read())
        else:continue
        index.append(dict(archive=name,files=len(items),screened_scripts_and_notes=len(regular),bytes=f.stat().st_size))
    table('archive_index.csv',index)
    return dict(top_level_projects_and_files=len(counts),archives=len(index),local_files_excluding_environments=len(fs),counts=dict(sorted(counts.items())),keyword_hits=hits)
def prompt():
    base=src/'robot_coupling_lab/side_prompt_pair_20261108/downloaded/side_prompt_pair_20261108'
    stats=[]
    for path in sorted(base.glob('worker*/init*')):
        ls=[json.loads((path/(a+'_result.json')).read_text()) for a in ['left','right']]
        assert all(s['initial_image_and_qpos_equal'] for s in ls)
        assert ls[0]['prompt'].replace('left','right')==ls[1]['prompt']
        with np.load(path/'left_trajectory.npz',allow_pickle=False) as a,np.load(path/'right_trajectory.npz',allow_pickle=False) as b:
            assert a['action'].shape==b['action'].shape==(220,7)
            d=np.any(a['action']!=b['action'],axis=1)
            stats.append(dict(init=ls[0]['initial_state'],different_commands=int(d.sum()),first=int(np.where(d)[0][0]),
                  proxy_last10=sum(int(z['proxy'][-10:].all())for z in (a,b)),
                  proxy_any10=sum(int(any(z['proxy'][i:i+10].all()for i in range(211)))for z in (a,b)),
                  old_goal_ever=sum(s['ever_original_libero_goal'] for s in ls)))
    assert len(stats)==3
    return sorted(stats,key=lambda r:r['init'])
def gct():
    with (robot/'outputs/Recovery_Decisions/gct_points.csv').open() as f:
        r=[x for x in csv.DictReader(f) if x['cut']=='40']
    assert len(set(x['world'] for x in r))==len(r)==120 and all(x['cut']=='40' for x in r)
    out={}
    for name,rs in [('all',r),('source_agrees',[x for x in r if x['agrees']=='1'])]:
        y=np.array([[int(x[k]) for k in ('noop','geometry_stage','bounded_geometry','readiness_gate6')]for x in rs])
        diff=y[:,1:]-y[:,0:1]
        out[name]=dict(total=len(rs),noop_success=int(y[:,0].sum()),noop_failed=int((y[:,0]==0).sum()),
           rescued_by_some=int((diff.max(1)>0).sum()),no_rescue_among_failures=int(((y[:,0]==0)&(diff.max(1)==0)).sum()),
           at_risk_among_successes=int((diff.min(1)<0).sum()),rescues=int((diff>0).sum()),harms=int((diff<0).sum()),
           ties=int((diff==0).sum()),zero_mse=float((diff**2).mean()))
    return out
if __name__=='__main__':
    r=dict(inventory=archive_index(),language_pair=prompt(),gct=gct())
    doc=json.dumps(r,ensure_ascii=False,indent=2)
    (here/'folder_check.json').write_text(doc+'\n')
    print(doc[:2800])
