from pathlib import Path
import hashlib,json,sys,time
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return [json.loads(x)for x in p.read_text().splitlines()]
def main(split):
    n,workers=(12,4) if split=='dev' else (384,8)
    blocks=[Path(split)/f'part{i}' for i in range(workers)]
    def wait(name):
        for j in range(300):
            if all((p/name).is_file()for p in blocks):return
            time.sleep(2)
        raise RuntimeError(name)
    wait('public.jsonl')
    r=sorted((x for p in blocks for x in rows(p/'public.jsonl')),key=lambda x:x['scene'])
    assert len(set(x['physical_id']for x in r))==n and [x['scene']for x in r]==list(range(n))
    assert all(sorted(f['slot']for f in a['history'])==[0,1,2] for a in r)
    prev=set()
    for tag in ('../public.jsonl','../dev/public.jsonl'):
        prev.update(q['physical_id'] for q in rows(Path(tag)))
    assert len(prev)==204 and not prev.intersection(q['physical_id']for q in r)
    f=Path('dev/public.jsonl' if split=='dev'else 'public.jsonl')
    t=f.with_suffix('.tmp');t.write_text(''.join(json.dumps(x)+'\n'for x in r));t.replace(f)
    print(split,'public',n,sha(f),flush=True)
    wait('sealed.jsonl')
    hashes={str(p/'sealed.jsonl'):sha(p/'sealed.jsonl') for p in blocks}
    for p in blocks:assert next(x['hash']for x in rows(p/'sealed.jsonl')if x['file']=='public.jsonl')==sha(p/'public.jsonl')
    hashes.update({str(f):sha(f)})
    with (Path(split)/'seal.json').open('x')as fp:json.dump(hashes,fp,indent=1)
    print(split,'sealed',sha(Path(split)/'seal.json'),flush=True)
if __name__=='__main__':main(sys.argv[1])
