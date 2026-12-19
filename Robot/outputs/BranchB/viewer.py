"""Create a static offline viewer from the stored policy inputs and selected trajectories."""
from score import *
import base64
from struct import unpack
def middle():
    decisions=read(R/'decisions.json')
    record=read(R/'questions.json')
    brief=read(R/'p2.json')
    mask=np.array(read(R/'review1.json'))*np.array(read(R/'review2.json'))
    errors=np.load(R/'phys/worst.npz')
    print(errors.files)
    def pic(s,g):
        p=(M/f'{s}_{g:03d}.bin').read_bytes()
        out=[]
        for j in range(4):
            x=p[j*32768:(j+1)*32768]
            count,qual,n=unpack('<BBI',x[:6]);start=34+4*count
            out.append(base64.b64encode(x[start:start+n]).decode())
        return out
    parts={}
    for s in ['W','U','L']:
        parts[s]=[pic(s,g)for g in range(N)]
    errs=np.stack([errors[x]for x in ('position_m','geodesic_deg','joint_rms_rad')],-1)
    result=dict(signals={m:read(R/'mechanism.json')[m]['phase_scores']for m in models},groups=G.tolist(),desc=record,methods=decisions,review=mask.tolist(),
          frames=read(M/'stats.json'),images=parts,
          strongest={m:brief[m]['best']for m in models},
          counts={m:{k:v['success_count'] for k,v in brief[m]['methods'].items()}for m in models},
          err=errs.round(7).tolist(),endpoint=E.astype(int).tolist())
    return json.dumps(result,separators=(',',':'),ensure_ascii=False).replace('</','<\\/')
if __name__=='__main__':
    (R/'explore.html').write_text((R/'layout.html').read_text().replace('__PAYLOAD__',middle()))
