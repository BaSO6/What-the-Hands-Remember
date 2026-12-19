import sys,hashlib,subprocess,json,os
from pathlib import Path
from seal import sha
from pre import write
from environment import calibration
def call(*args):
    subprocess.run([sys.executable,'-B',*args],check=True)
def main():
    write(True)
    assert calibration().tolist()==json.loads(Path('tables/dev_counts.json').read_text())
    assert sha(Path('tables/key.json'))=='d0d90416d0f1b3699b14210b830d1df06ff1cab8423d9ca0f4d7616ac48c8a5c'
    for p in ['phys','extension/phys']:
        if (Path(p)/'data').is_dir() and '--fast' not in sys.argv:
            call(p+'/verify.py','--jobs','6')
        else:
            meta=json.loads(Path(p+'/physics.json').read_text())
            assert sha(Path(p+'/endpoints.npy'))==meta['endpoints']
            assert sha(Path(p+'/sensors.npy'))==meta['sensors']
            print('Trace reconstruction skipped',p,flush=True)
    for p in ['commit','score','exmem','verify_fit','explan','exscore','diagnostics','controller','check_platform','supplement','bound','dual','same']:
        call('run/'+p+'.py','--verify')
    call('geometry/geometry.py','--verify')
    call('run/margin_audit.py')
    print('All available checks passed.')
if __name__=='__main__':main()
