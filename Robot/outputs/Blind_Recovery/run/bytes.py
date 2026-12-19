from hold import tab
from seal import *
def packs():
    mem=Path('results/test.bin').read_bytes()
    c=tab('compression')
    for name,slots in c['codes'].items():
        out=bytearray()
        for i in range(0,len(mem),2):
            w,d=divmod(int.from_bytes(mem[i:i+2],'big'),8)
            out.append((slots[w]<<3)|d)
        yield name,bytes(out)
def write():
    summary={}
    for name,data in packs():
        f=Path('results')/(name+'.bin')
        with f.open('xb')as fp:fp.write(data)
        summary[name]=sha(f)
    with open('results/compact.lock','x')as f:json.dump(dict(t=time.time(),records=summary,table=sha(Path('tables/compression.json')),src=sha(Path('results/test.bin'))),f)
if __name__=='__main__':write()
