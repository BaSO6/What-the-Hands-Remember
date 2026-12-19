"""Wait for this experiment only, then audit and export. Never controls other jobs."""
import time,json,subprocess,tarfile,hashlib,os
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;O=P/'results'
while not all((O/f'diagnostics{i}_complete.json').exists() for i in [0,1]):
 if list(O.glob('failure_*.txt')):
  (P/'attention_required.json').write_text(json.dumps({'reason':'worker failure','files':[str(x) for x in O.glob('failure_*.txt')]}));raise SystemExit(1)
 time.sleep(30)
for script in ['summarize.py','postprocess.py','interface_analysis.py']:
 subprocess.run(['bash','run_python.sh',f'transfer24_20261109/{script}'],cwd=R,check=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':'0'})
files=[]
for pattern in ['*.json','*.md','*.py','results/**/*.json','results/**/*.jsonl','results/*.md','results/*.png']:
 files.extend(P.glob(pattern))
files=sorted(set(x for x in files if x.is_file()))
manifest={str(x.relative_to(P)):hashlib.sha256(x.read_bytes()).hexdigest() for x in files};(P/'export_manifest.json').write_text(json.dumps(manifest,indent=2))
with tarfile.open(P/'results_export.tar.gz','w:gz') as tar:
 for x in files+[P/'export_manifest.json']:tar.add(x,arcname=str(x.relative_to(P)))
(P/'COMPLETED.json').write_text(json.dumps({'status':'completed','unix':time.time(),'files':len(files),'raw_trajectories':'retained in results/eval and results/source; not included in compact export'}))
