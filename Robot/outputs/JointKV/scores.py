"""Full-vocabulary softmax probabilities at T=1. No renormalization in menus."""
import csv, math
from native import *

def savecsv(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

class Scores:
    def __init__(self,file):
        data=torch.load(file,weights_only=True,map_location='cpu')
        self.name=file.stem
        self.input=data['input_record']
        self.nodes=data['nodes']
        self.lookup={node:i for i,node in enumerate(self.nodes)}
        self.logits=data['logits'].double()
        self.logp=self.logits.log_softmax(-1)
        self.greedy=()
        while self.greedy in self.lookup and len(self.greedy)<7:
            self.greedy+=(self.logp[self.lookup[self.greedy]].argmax().item(),)
        require(self.logp.shape==(len(self.nodes),32064),'vocab')

    def at(self,t):
        return self.logp[self.lookup[t]]

    def calc(self,t):
        require(len(t)==7 and min(t[:6])>31745 and max(t[:6])<=31999,t)
        lp=[self.at(t[:j])[v].item() for j,v in enumerate(t)]
        l6=sum(lp[:6])
        last=self.at(t[:6])
        plus=t[6]>=31809
        grip=last[31809:] if plus else last[:31809]
        band=last[31809:32000] if plus else last[31744:31809]
        a=l6+grip.logsumexp(0).item()
        b=l6+band.logsumexp(0).item()
        err=0.
        paths=1
        if 31999 in t[:6]:
            require(self.name=='31_t01' and t[2]==31999 and t[:6].count(31999)==1,t)
            for z in range(32000,32064):
                alt=t[:2]+(z,)+t[3:6]
                if alt in self.lookup:
                    L=sum(self.at(alt[:j])[v].item() for j,v in enumerate(alt))
                    end=self.at(alt)
                    a=float(np.logaddexp(a,L+(end[31809:] if plus else end[:31809]).logsumexp(0).item()))
                    paths+=1
                else:
                    err+=math.exp(sum(lp[:2])+self.at(t[:2])[z].item())
        return dict(p=math.exp(a),logp=a,omitted_upper=err,p_band=math.exp(b),
                    p_seq=math.exp(sum(lp)),logp6=l6,paths=paths,
                    **{f'lp{j+1}':v for j,v in enumerate(lp)})

def run(out,dirs):
    torch.set_num_threads(3)
    out.mkdir(parents=True,exist_ok=False)
    commands,mug,worlds,nodes,interactions=[],[],[],[],[]
    byname={p.stem:p for d in dirs for p in sorted(d.glob('??_t??.pt'))}
    for name,file in sorted(byname.items()):
        sc=Scores(file)
        D=design(name)
        local=read(G/'physics'/(D[0]['world']+'.json'))
        require(sc.input['token_ids']==D[0]['token_ids'] and sc.input['tick']==local['tick'],'source')
        rows=[]
        for i,r in enumerate(D):
            t=tuple(r['token_ids'])
            rec=sc.calc(t)
            rows.append(dict(world=name,index=i,**rec,
                             hit=int(bool(local['responses'][r['id']]['touch'])),
                             **dict(zip(('x','y','z','rx','ry','rz','g'),t))))
        commands.extend(rows)
        if name=='26_t06':
            t=tuple(D[0]['token_ids'])
            for u,v in itertools.product(range(13),repeat=2):
                p=t[:3]+(t[3]+u,t[4]-v)+t[5:]
                mug.append(dict(u=u,v=v,**sc.calc(p)))
        p=np.array([r['p'] for r in rows])
        y=np.array([r['hit'] for r in rows])
        menu_mass=float(p.sum())
        require(0<menu_mass<=1,'mass')
        cross=[]
        with (G/'data/tables.csv').open() as f:
            for r in csv.DictReader(f):
                if not r['world'].endswith(name):continue
                ids=[int(r[k].split('/')[-1]) for k in ('c00','c01','c10','c11')]
                cell=p[ids]
                I=int(y[ids]@[1,-1,-1,1])
                omega=abs(I)*(min(cell[0],cell[3])+min(cell[1],cell[2]))
                cross.append(dict(world=name,bins=int(r['bins']),i=r['i'],j=r['j'],I=I,
                                  **dict(zip(('p00','p01','p10','p11'),cell)),mass=cell.sum(),
                                  log_odds=float(np.log(cell)@[1,-1,-1,1]),omega_absolute=omega))
        interactions.extend(cross)
        shared=set()
        for n in sc.nodes:
            if len(n)<6 and any(n+(v,) in sc.lookup for v in [31999]) and n not in shared:
                shared.add(n)
        bound=sum(math.exp(sum(float(sc.at(t[:j])[v]) for j,v in enumerate(t)))*
                  sc.at(t)[32000:].exp().sum().item() for t in shared) if any(r['omitted_upper'] for r in rows) else 0.
        top=sc.logits.topk(2,dim=1)
        margins=top.values[:,0]-top.values[:,1]
        nominal=tuple(D[0]['token_ids'])
        winner=sc.logits.argmax(1)
        second=torch.where(winner==top.indices[:,0],top.indices[:,1],top.indices[:,0])
        for i,node in enumerate(sc.nodes):
            nodes.append(dict(world=name,consumed=' '.join(map(str,node)),position=len(node)+1,
                         top1=int(winner[i]),top2=int(second[i]),gap=float(margins[i]),
                         eos=float(sc.logp[i,2].exp()),band=float(sc.logp[i,31744:32000].exp().sum())))
        worlds.append(dict(world=name,tick=local['tick'],strict=int(local['state_1e10']),local=int(local['local_ok']),
                      greedy_match=int(sc.greedy==nominal),greedy_prefix=' '.join(map(str,sc.greedy)),
                      logged=' '.join(map(str,nominal)),min_logged_gap=min(float(margins[sc.lookup[nominal[:j]]]) for j in range(7)),
                      menu_mass=menu_mass,menu_error_bound=bound,missed_mass=1-menu_mass,
                      menu_band=sum(r['p_band'] for r in rows),nominal=p[0],menu_touch_mass=p@y,
                      nonzero_interactions=sum(r['I']!=0 for r in cross),max_cell_omega=max(r['omega_absolute'] for r in cross)))
        print(worlds[-1],flush=True)
    for stem,rs in [('commands',commands),('mug',mug),('worlds',worlds),('prefixes',nodes),('tables',interactions)]:
        if rs:savecsv(out/(stem+'.csv'),rs)

if __name__=='__main__':
    run(Path(sys.argv[1]),list(map(Path,sys.argv[2:])))
