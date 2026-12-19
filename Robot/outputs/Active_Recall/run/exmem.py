from seal import *
def compute():
    d=Path('extension')
    f=d/'phys'/'public.jsonl'
    assert sha(f)=='9f5bdbdf0b93bc4a222c4532889480368e5500c40482a38e167626673e2efa72'
    b=b''.join(encode(r['history'])for r in map(json.loads,f.read_text().splitlines()))
    p=d/'history.bin'
    if p.exists():assert p.read_bytes()==b
    else:
        p.write_bytes(b)
        (d/'history.lock').write_text(json.dumps(dict(t=time.time(),sha=sha(p))))
    print(sha(p))
if __name__=='__main__':compute()
