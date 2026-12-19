from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent/'fit'
a=np.load(D/'attention.npz')['fisher'].reshape(4,6,32)
f=a.sum(-1,keepdims=True)
h=a/f
assert (f>0).all()
dose=np.loadtxt(D/'intervention.csv',skiprows=1,delimiter=',')[:,:,None]
for k,m in [('transfer',dose),('equal',np.ones_like(dose)),('root',dose*np.sqrt(f))]:
    prior=.9*h*m/m.sum(1,keepdims=True)/4+.10/768
    assert np.isclose(prior.sum(),1.)
    prior.astype('f').tofile(D/(k+'.bin'))
    print(k,prior.sum((0,2)))
