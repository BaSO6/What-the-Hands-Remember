"""Portable paired evaluation and full precision-shift control."""
import measures as M, score
import numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
def summarize():
    comparisons=[];control=[];summary=[]
    for stage,n in [('dev',26),('fresh',18)]:
        M.here=D/stage
        for tag in ['fp32','round','cross']:
            states=score.score(stage,tag,True,True)
            assert len(states)==4*n
            for k in ['transfer','phys','equal']:
                for j in ['fisher','equal']:
                    if k==j:continue
                    row=score.compare(states,k,j,'position')
                    comparisons.append(dict(stage=stage,mode=tag,**row))
                    if j=='fisher':print(stage,tag,k,round(row['reduction'],4),row['wins'],row['task_wins'],row['stable'])
            for method in ['transfer','phys','equal','fisher']:
                group=[r for r in states if r['method']==method]
                summary.append(dict(stage=stage,mode=tag,method=method,**{k:np.mean([r[k] for r in group]) for k in group[0] if k not in ['world','task','method']}))
        for f in sorted((D/stage/'fp32').glob('*.npz')):
            z=np.load(f);b=np.load(D/stage/'stress'/f.name)
            data={k:b[k] for k in ['T','raw','raw_cond','raw_greedy']}
            for suf in ['','_cond','_greedy']:data['shift'+suf]=z['raw'+suf]
            path=D/stage/'shift';path.mkdir(exist_ok=True)
            dest=path/f.name
            np.savez_compressed(dest,**data)
            r=M.evalone(dest,'total',['shift'])[1][0];control.append(dict(stage=stage,**r))
        print('uncompressed shift',stage,np.mean([r['position'] for r in control if r['stage']==stage]))
    M.save(D/'results/precision_pairs.csv',comparisons)
    M.save(D/'results/precision_means.csv',summary)
    M.save(D/'results/shift.csv',control)
if __name__=='__main__':summarize()
