"""One prompt, fixed total budget. No evaluation trajectories required."""
from pathlib import Path
import torch,sys,json,argparse
from packet import bf,raw,capacity
import robust,coder,stress
folder=Path(__file__).resolve().parent
config=dict(trial='stress',candidate='transfer')
encode,decode=dict(compact=(coder.encode_all,coder.unpack),robust=(robust.encode,robust.restore),stress=(stress.encode_stress,stress.restore))[config['trial']]
def compress(x,method=None):
    if x.device.type!='cpu' or x.ndim!=3 or tuple(x.shape[::2])!=(64,128) or x.dtype!=torch.bfloat16:
        raise ValueError('Expected CPU BF16 [64,n,128] with K followed by V')
    if x.shape[1]<270 or not torch.isfinite(x).all():raise ValueError('Invalid KV')
    method=method or config['candidate']
    if method not in ['transfer','root','equal','fisher']:raise ValueError('Unknown method')
    _,s,_=next(encode(x.detach(),[method]))
    assert len(s)==capacity(x.shape[1])
    return s
def restore(buf):
    if len(buf)<capacity(270) or (len(buf)-16384)%4096:raise ValueError('Invalid size')
    return decode(buf)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['encode','decode']);p.add_argument('source',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('--method',choices=['transfer','root','equal','fisher'])
    r=p.parse_args()
    s=r.source.read_bytes()
    y=compress(bf(s).reshape(64,-1,128),r.method) if r.action=='encode' else raw(restore(s))
    with r.dest.open('xb') as f:f.write(y)
    print(config['trial'],r.method or config['candidate'],len(s),'->',len(y))
