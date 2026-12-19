"""Frozen supplemental DEV policy. No trajectory or label import at inference."""
from core import desc,expit,read,A,np,Path
from menu import make_menu
import hashlib
class Increment:
    def __init__(self,folder):
        p=Path(folder)/'BCE_increment_DEV.npz'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==read(p.with_suffix('.json'))['sha256']
        self.w=dict(np.load(p,allow_pickle=False))
    def score(self,task,tick,proprio,nominal):
        w=self.w;state=np.r_[proprio,nominal];mask=make_menu(nominal)['feasible']
        assert state.shape==(16,) and np.isfinite(state).all()
        x=np.r_[np.eye(10)[task],(tick-w['clock'][0])/w['clock'][1],(state-w['Current_mu'])@w['Current_proj']]
        s=expit(desc(x[None])@w['Current_S'])[0]
        b=6 if mask[6] and round(s[6]-s[0],12)>0 else 0
        inc=(desc(np.r_[x,float(b>0)][None])@w['beta'])[0];inc[b]=0.
        assert np.isfinite(inc).all()
        valid=np.where(mask,inc,-np.inf);j=int(valid.argmax())
        full=j if round(valid[j],12)>(0. if b else w['threshold']) else b
        k=int(valid[1:].argmax())+1
        rank=k if b and round(valid[k],12)>0 else b
        return dict(reference=str(A[b]),rank=str(A[rank]),full=str(A[full]),delta=inc.tolist())
