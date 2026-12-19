"""Recompute reported endpoints, logits-to-decisions, compressed memory, physical scoring."""
import subprocess,os,sys
from pathlib import Path
import json,hashlib
def check(file,h):
    assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==h,file
for n in ['decisions','new_decisions']:
    lock=json.loads(Path('results/'+n+'.lock').read_text())
    for f,h in lock['inputs'].items():check(f,h)
    check('results/'+n+'.json',lock['hash'])
for n in ['protocol','novel_protocol']:
    h,p=Path('results/'+n+'.lock').read_text().split()
    check(p,h)
for n in ['dev','test']:
    h=json.loads(Path('results/'+n+'.lock').read_text())
    check('results/'+n+'.bin',h['sealed'])
    check('run/seal.py',h['writer'])
check('tables/held_language.json','239dff915eca330c88f33a1224b87e3c384b62ba4f48d84d32a11345feb1c5b1')
check('tables/novel_language.json','ef50d85257f500c8964481b4fe2f13c462ca795d944df66e8374397855d234aa')
for n in ['dev','formal']:
    subprocess.run([sys.executable,'-B','verify.py',n],check=True,cwd='phys')
for f in ['decide','newdecide','evaluate','detail','boundary']:
    subprocess.run([sys.executable,'-B','run/'+f+'.py','--verify'],check=True)
check('tables/transfer_language.json','9e854d239051ecd1520bbde8932ebb432b20fbc8c6cc138b051cf5ba4632b800')
subprocess.run([sys.executable,'-B','verify_shift.py'],check=True,cwd='phys/blindshift')
subprocess.run([sys.executable,'-B','verify_confirm.py','formal'],check=True,cwd='phys/confirm')
for f in ['confirm_write','confirm_decide','confirm_eval','attribution','role_decide','role_eval','explain','one_shot']:
    subprocess.run([sys.executable,'-B','run/'+f+'.py','--verify'],check=True)
print('All checks passed')
