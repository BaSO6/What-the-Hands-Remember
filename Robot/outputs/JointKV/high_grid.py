"""Two passes with a probability-only selection. Keep first 3 tokens fixed."""
import stream
from stream import *
from scores import savecsv,Scores
name='26_t06'
fixed=(31884,31878,31885)
axes=('x','y','z','rx','ry','rz','g')
def gen(paths,directory):
    nodes=sorted({p[:k] for p in paths for k in range(len(p)+1)})
    stream.support=lambda *args:nodes
    stream.run([name],directory,mug=False)

def build(where):
    torch.set_num_threads(3)
    # Probe every interior b5 for each of the two leading b4 tokens.
    sc=Scores(STORE/'strict4'/(name+'.pt'))
    rx=sorted(sc.at(fixed).topk(2).indices.tolist())
    print('rx',rx)
    directory=where/'probe'
    if not directory.exists():
        gen([fixed+(a,b) for a in rx for b in range(31746,31999)],directory)
        torch.mps.empty_cache()
    ps=Scores(directory/(name+'.pt'))
    require(torch.equal(sc.at(fixed),ps.at(fixed)),'same logits')
    py=sum(ps.at(fixed)[a].exp()*ps.at(fixed+(a,)).exp() for a in rx)
    ry=py.topk(12).indices.tolist()
    pz=sum((ps.at(fixed)[a]+ps.at(fixed+(a,))[b]).exp()*
           ps.at(fixed+(a,b)).exp() for a,b in itertools.product(rx,ry))
    rz=pz.topk(6).indices.tolist()
    for axis,levels,p in [('ry',ry,py),('rz',rz,pz)]:
        require(min(levels)>31745 and max(levels)<31999,'endpoint')
        print(axis,levels,p[levels].tolist())
    paths=[fixed+t for t in itertools.product(rx,ry,rz,(31872,31744))]
    out=Path(sys.argv[1]) if len(sys.argv)>1 else OUT/'high'
    out.mkdir(exist_ok=True,parents=True)
    rows=[dict(id=i,**dict(zip(axes,t))) for i,t in enumerate(paths)]
    if not (out/'design.csv').exists():savecsv(out/'design.csv',rows)
    import csv
    with (out/'design.csv').open() as f: require([{k:int(v) for k,v in r.items()} for r in csv.DictReader(f)]==rows,'frozen design')
    print('design ready',len(rows))
    directory=where/'main'
    if not directory.exists():
        gen([t[:6] for t in paths],directory)
        torch.mps.empty_cache()
    sc2=Scores(directory/(name+'.pt'))
    for t in sc2.nodes:
        if t in ps.lookup:require(torch.equal(ps.at(t),sc2.at(t)),t)
    result=[dict(**r,**sc2.calc(t)) for r,t in zip(rows,paths)]
    savecsv(out/'scores.csv',result)
    print('covered',sum(r['p'] for r in result))

if __name__=='__main__':build(STORE/'high')
