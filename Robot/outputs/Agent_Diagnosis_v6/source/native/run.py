"""Run CPU-only analysis on the portable data. Use --collect only in the full research checkout."""
from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parent
gather='--collect' in sys.argv
for filename in (['export'] if gather else [])+['feasibility','transfer','choose','evaluate_native','check','factorial']:
    args=['--collect'] if gather and filename=='factorial' else []
    print(filename,flush=True)
    run=subprocess.run([sys.executable,'-B',str(root/(filename+'.py')),*args],stdout=subprocess.PIPE,check=True)
    if run.stdout:
        (root/(filename+'.txt')).write_bytes(run.stdout)
        print(run.stdout.decode(),flush=True)
