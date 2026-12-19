import os,sys,json,subprocess,hashlib,time
from pathlib import Path
p=Path(__file__).resolve().parent;r=p.parent
if (p/'launch.json').exists():raise SystemExit('Already launched; use existing status / explicit recovery.')
sources={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in p.glob('*.py')}
sources['config.json']=hashlib.sha256((p/'config.json').read_bytes()).hexdigest()
metadata={'unix':time.time(),'source_hashes':sources,'workers':[]}
for i in [0,1]:
 log=open(p/f'worker{i}.log','ab');env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(i)
 cmd=['bash','-c','bash run_python.sh transfer24_20261109/train_eval.py --worker '+str(i)+' && bash run_python.sh transfer24_20261109/diagnostics.py --worker '+str(i)]
 process=subprocess.Popen(cmd,cwd=r,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 metadata['workers'].append({'worker':i,'pid':process.pid,'log':str(p/f'worker{i}.log')})
(p/'launch.json').write_text(json.dumps(metadata,indent=2));print(json.dumps(metadata,indent=2))
