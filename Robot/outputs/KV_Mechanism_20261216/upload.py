import subprocess as sp, concurrent.futures as cf,time,sys
from pathlib import Path
def upload(f):
 start=time.time()
 for i in range(25):
    try:
        file='/root/kv_mechanism_20261216/data/vla/'+f.name
        cmd=['ssh','-o','ConnectTimeout=20','-o','ServerAliveInterval=25','zenith']
        size=int(sp.check_output(cmd+[f'test ! -f {file} && echo 0 || stat -c%s {file}']))
        print(time.ctime(),f.name,size,f.stat().st_size,flush=True)
        if size==f.stat().st_size: return
        with f.open('rb') as fp:
            fp.seek(size)
            sp.run(cmd+[f'cat >> {file}'],stdin=fp,check=True)
    except Exception as e: print(str(e),flush=True);time.sleep(15)
 raise ValueError(f)
with cf.ThreadPoolExecutor(3) as ex:list(ex.map(upload,sorted(Path('../../work/g12/model').glob('*.safetensors'))))
