import json,time,sys,importlib,traceback
from pathlib import Path
from engine_h import Engine
name=sys.argv[1];p=Path(name)
eng=Engine(name);(p/'environment.json').write_text(json.dumps(eng.info,indent=2))
start=time.time()
while time.time()-start<1500:
    if (p/'STOP').exists():break
    files=sorted(p.glob('*.todo'))
    if not files:time.sleep(2);continue
    job=files[0].with_suffix('.active');files[0].rename(job)
    try:
        cfg=json.loads(job.read_text())
        print('running',cfg,flush=True)
        assert cfg['stage'] in ('infer','hold','extra')
        import styles,bank
        importlib.reload(styles);importlib.reload(bank)
        mod=importlib.import_module(cfg['stage']);importlib.reload(mod).run(eng,cfg)
        print('done',job.name,flush=True);job.rename(job.with_suffix('.done'))
    except Exception:
        traceback.print_exc();job.rename(job.with_suffix('.error'))
    start=time.time()
