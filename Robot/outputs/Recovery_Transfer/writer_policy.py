"""A four-attempt history writer, blind to the future object and terminal outcomes.

Fit only the original 180 training targets. The writer receives just the nominal
exposure at t=0 for each of three targets. Pick one offset per target, then acquire
the same three profiles there. All candidate policies use the identical reader.
"""
import numpy as np
from action_model import POS

MOVES=np.arange(1,5)
PROFILES=np.array([0,5,10])
OPTIONS=MOVES[:,None]+PROFILES
NAMES=('original','nearest','nearest10','maximum_hit','information','disagreement',
       'conflict','effect','conflict_effect','left40','left20','right20','right40')

def offset(uv):
    assert uv.ndim==2 and uv.shape[1]==2 and len(uv)%3==0
    slot=np.arange(len(uv))%3-1
    v=np.tan(np.deg2rad(21.5))
    dep=.397/(.573576436-(.5-uv[:,1])*2*v*.819152044)
    return np.round(1000*((uv[:,0]-.5)*2*v*320/192*dep-.18*slot),8)

class Writer:
    def __init__(self,t,y):
        a,x=t
        assert y.shape==(180,15)
        self.y=y.astype(float)
        self.r=offset(x[:,0,0,8:10])
        assert np.all(x[:,:,0,8:10]==x[:,0:1,0,8:10])
        valid=y.any(1)&(y[:,0]==0)
        self.valid=valid
        pair=valid[:,None]&valid[None,:]&np.triu(np.ones((len(y),len(y)),bool),k=1)
        u,v=np.where(pair)
        self.u=u;self.v=v
        win=self.y
        conflict=(win[u]*win[v]).sum(1)==0
        obs=win[:,OPTIONS]
        # Same lateral change, evaluated with each of the three matched profiles.
        change=obs-win[:,None,PROFILES]
        discrepancy=((obs[u]-obs[v])**2).sum(2)
        treatment=((change[u]-change[v])**2).sum(2)
        self.objectives={'disagreement':discrepancy,'conflict':conflict[:,None]*discrepancy,
            'effect':treatment,'conflict_effect':conflict[:,None]*treatment}
        self.observed=obs
        self.codes=obs@np.array([1.,2.,4.])
    def choose(self,uv,random_offset):
        ray=offset(uv)
        kernel=np.exp(-.5*((ray[:,None]-self.r[None,:])/10.)**2)
        weights=kernel*self.valid[None,:]
        nearby=lambda c:MOVES[abs(ray[:,None]+c-POS[MOVES]).argmin(1)]
        pick=lambda s:MOVES[np.round(s,10).argmax(1)]
        out={'original':np.array(random_offset,dtype=int),'nearest':nearby(4.),'nearest10':nearby(10.),
            'maximum_hit':pick(weights@self.observed.max(2))}
        # Empirical best expected terminal utility if the three training
        # success bits at the selected offset could be observed perfectly.
        v=np.zeros((len(ray),4))
        for j in range(4):
            for c in range(8):
                s=(self.codes[:,j]==c)
                if np.any(s):v[:,j]+=(weights[:,s]@self.y[s]).max(1)
        out['information']=pick(v)
        # Batch to avoid a deployment table of all pairs x all test targets.
        for tag,mat in self.objectives.items():
            s=np.vstack([(K[:,self.u]*K[:,self.v])@mat for K in np.array_split(kernel,max(1,len(ray)//96))])
            out[tag]=pick(s)
        for j,k in enumerate(('left40','left20','right20','right40')):
            out[k]=np.full(len(ray),j+1,dtype=int)
        assert tuple(out)==NAMES and all(np.isin(v,MOVES).all() for v in out.values())
        return out

def commands(offsets):
    pos=np.asarray(offsets,dtype=int)
    return np.column_stack([np.zeros(len(pos),int),pos,pos+5,pos+10])
