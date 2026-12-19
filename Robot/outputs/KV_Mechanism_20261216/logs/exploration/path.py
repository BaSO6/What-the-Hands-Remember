"""Alternative to renormalization. Terminate at the first edge absent from the retained tree."""
from pathlib import Path
s=Path('src/audit.py').read_text().replace("mass=np.stack", "cond=np.stack([a[k+'_N_cond'] for k in pol],axis=2);mass=np.stack")
s=s.replace('def each(fp):','data=[]\ndef each(fp):').replace('for c in np.unique(T[sel,j]):','''if not j:continue
        ix=np.unique(T[sel,j],return_index=True)[1]
        branch=cond[sel,j,:][ix]
        reach=cond[sel,:j,0][0].prod()
        other=1-branch.sum(0)
        assert min(other)>-1e-12
        prob=np.vstack([branch,other.clip(1e-15)])
        prob/=prob.sum(0)
        A[k,1]-=reach*(prob[:,0]*np.log(prob[:,0])).sum()
        if not k:single+=rel_entr(prob[:,:1],prob[:,1:]).sum(0)
        A[k,3:]+=reach*rel_entr(prob[:,:1],prob[:,1:]).sum(0)
        for c in np.unique(T[sel,j]):''').replace('A[k,1]-=n[0]*np.log(frac[0])','').replace('A[k,3:]+=n[0]*np.log(frac[0]/frac[1:])','')
s=s.replace('np.testing.assert_allclose(A.sum(0)[3:],KL,atol=1e-13)','data.append(A.copy());KL=A.sum(0)[3:]').replace('results/g10.csv','results/exit.csv').replace('results/audit.json','results/exit.json')
s=s.replace('A=np.zeros((2,6))','single=np.zeros(3);A=np.zeros((2,6))').replace('A[0,3:].argmin()', 'single.argmin()').replace('results/exit','results/path');exec(s);S=np.array(data).sum(0);print(S[1]/S.sum(0))
