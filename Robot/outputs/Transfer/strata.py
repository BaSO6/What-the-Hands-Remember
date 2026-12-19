"""Show whether the matched-precision difference is carried by common trajectories."""
import score,measures as M
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
def main():
    areas=[];both=[];dev={f.stem for f in (D/'dev/design').glob('*.json')}
    for tag in ['fp32','round','cross']:
        joined=[]
        for stage in ['dev','fresh']:
            cases=M.read(D/'results'/stage/tag/'states.csv')
            for row in cases:joined.append(dict(row,world=stage+'_'+row['world']))
            parts={}
            if stage=='dev':
                groups={r['world']:r['win'] for r in M.read(D/'results/old_split.csv')}
                for key,i in [('old_win','1'),('old_loss','0')]:
                    parts[key]=[r for r in cases if groups[r['world']]==i]
            else:
                parts['overlap']=[r for r in cases if r['world'] in dev]
                parts['other']=[r for r in cases if r['world'] not in dev]
            for part,sub in parts.items():
                for k in ['transfer','phys','equal']:
                    row=score.compare(sub,k,'fisher','position')
                    areas.append(dict(stage=stage,mode=tag,group=part,**row))
        for k in ['transfer','phys','equal']:
            r=score.compare(joined,k,'fisher','position')
            both.append(dict(mode=tag,**r))
    M.save(D/'results/precision_strata.csv',areas)
    M.save(D/'results/precision_pooled.csv',both)
if __name__=='__main__':main()
