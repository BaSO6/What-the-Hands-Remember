"""Export literal frozen features and labels, independent of the study's autograd path."""
from common import *
out={}
for tag in 'ABC':
    p=data(tag)
    for name,x in [('source',p.train[0]),('target',p.probe[0]),('anchor',feature('anchor_train')[0]),('control',p.ctl[0])]:
        out[f'{tag}_{name}']=x.float().numpy().reshape(-1,2,5,4864)
    out[tag+'_semantic']=C[splits[tag]+'_semantic'].float().numpy()
    out[tag+'_label']=p.labels.numpy()
    out[tag+'_true']=np.load(RES/f'candidates_{tag}.npz')['values'][:,:,0,:,:]
    out[tag+'_teacher']=torch.stack([p.n0,p.n1]).numpy()
np.savez_compressed(RES/'raw_vectors.npz',**out)
