from pathlib import Path
import hashlib,json,zipfile,os,shutil
r=Path('cpplus');d=r/'inputs'
raw=Path(os.environ['PREV']);res={}
def hh(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(4194304),b''):h.update(chunk)
 return h.hexdigest()
for p,manifest,loc in [(raw/'DEV31_20261211/delivery/E1_COMPLETE40_20261212.zip','SHA256SUMS.txt','work/e1'),(Path('outputs/DEV31_20261212/E2_DEV31_Repro.zip'),'E2/CHECKSUMS.sha256','E2'),(Path('outputs/DEV31_Next/DEV31_Next_Repro.zip'),'DEV31_Next/CHECKSUMS.sha256','devnext')]:
 with zipfile.ZipFile(p) as z:
  files=z.read(manifest).decode().splitlines()
  for row in files:
   sha,f=row.split(None,1);f=f.strip()
   assert hashlib.sha256(z.read(str(Path(manifest).parent/f))).hexdigest()==sha,f
   assert hh(Path(loc)/f)==sha,f
  res[p.name]={'sha256':hh(p),'n_valid':len(files),'bytes':p.stat().st_size}
  print(p.name,len(files),flush=True)
for f in ['DD_KV_v1/DD_KV_REPORT.md','DD_KV_v1/run_ddkv.py','DD_KV_v2/DD_KV_V2_REPORT.md','DD_KV_v2/distance_predictiveness_fdr.csv','CD_KVM/RUN_STATUS.md','CD_KVM/fit_reader.py','CP_KVM_ICML_2027/CP_KVM_FINAL_ICML_2027_PROGRAM.md','DEV31_20261211/decision_core.py']:
 res[f]={'sha256':hh(raw/f),'bytes':(raw/f).stat().st_size}
(d/'sources.json').write_text(json.dumps(res,indent=2))
