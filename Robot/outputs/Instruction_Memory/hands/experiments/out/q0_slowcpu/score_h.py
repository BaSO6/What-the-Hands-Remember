from pathlib import Path
from execute_h import lines,emit,hashfile
from stimuli import rows
import json,sys,analysis_h
def score(path,branch,partial=False):
    folder=Path(path);pred=[]
    if not partial:
        closed=json.loads((folder/'closed.json').read_text())
        for k,v in [('read','reads.jsonl'),('write','writes.jsonl'),('cfg','protocol.json')]:
            assert closed[k+'_sha256']==hashfile(folder/v)
    br={(x['initial_sha256'],x['action']):x for x in rows(branch)}
    for r in lines(folder/'reads.jsonl'):
        d=r['output'].strip()
        bad=int(d not in ('L','R')); ok=not r['writer_invalid'] and not bad
        ans=d if ok else 'invalid'
        y=int(br[r['physical_id'],ans]['left_success'if r['target']=='L'else 'right_success'])if ok else 0
        pred.append(dict(**{k:r[k]for k in ['scene','physical_id','arm','family','template','target','writer_invalid','round']},
            reader_invalid=bad,action=ans,success=y,correct=int(ok and d==r['target'])))
    out=folder/('partial'if partial else '.');out.mkdir(exist_ok=True)
    f=out/'predictions.jsonl';f.write_text('');emit(f,pred)
    info=analysis_h.analyze(out)
    for k,v in info['arms'].items():
        print(k,' '.join(f'{a}={v[a]:.3f}' for a in ['n','success','correct','B_correct','T_correct','D','writer_invalid','reader_invalid']))
    print(info['primary'])
if __name__=='__main__':score(sys.argv[1],sys.argv[2],len(sys.argv)>3)
