"""Exact probability pushforward through deterministic action decoding (not torque dynamics)."""
from core import *
from diagnose import softmax,kl

def main():
    seed_all(CONF['seed']);p=Policy();rows=[]
    # Decode all bins for each coordinate. Keeping other coordinates fixed is valid because
    # the official numerical decoder is coordinatewise; actuator dynamics are not assumed so.
    template=np.full(7,p.action_ids[128]);maps=[]
    for dim in range(7):
        values=[]
        for tok in p.action_ids:
            ts=template.copy();ts[dim]=tok;values.append(p.decode(ts)[1][dim])
        unique,index=np.unique(values,return_inverse=True);maps.append((unique,index))
    for f in sorted((OUT/'diagnostics').glob('*/*/base.npz')):
        a=np.load(f);probs=softmax(a['logits']);cat=softmax(a['catalog_logits']);coord=[]
        for dim,(vals,idx) in enumerate(maps):
            q=np.bincount(idx,weights=probs[dim],minlength=len(vals));qc=np.bincount(idx,weights=cat[dim],minlength=len(vals))
            ent=lambda x:float(-np.sum(x*np.log(np.maximum(x,1e-300))))
            coord.append({'dimension':dim,'token_categories':256,'distinct_decoded_commands':len(vals),'token_entropy':ent(probs[dim]),'command_entropy':ent(q),'catalog_token_KL':float(kl(probs[dim],cat[dim])),'catalog_command_KL':float(kl(q,qc)),'sent_command_outside_unit_interval_mass':float(q[np.abs(vals)>1].sum())})
        rows.append({'arm':f.parent.parent.name,'task':f.parent.name,'coordinates':coord})
    write_json(OUT/'interface_pushforward.json',{'rows':rows,'scope':'exact deterministic decode mapping, including gripper binarization and bin aliasing; not actuator torque or physical outcome equivalence'})
    print('INTERFACE_COMPLETE',len(rows),flush=True)
if __name__=='__main__':main()
