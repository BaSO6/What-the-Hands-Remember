from styles import *
from bank import *
import seal
def tab(s):return json.loads(Path('tables/'+s+'.json').read_text())
def run(e,job):
    assert sha(Path('results/test.bin'))==json.loads(Path('results/test.lock').read_text())['sealed']
    q=Path('results')/e.name
    L={x['id']:x['text']for x in tab('questions')}
    assert len(L)==99
    S=tab('selection')[e.name]['order']
    for j in (0,1):
        run_bank(e,q/f'hold_p{j}.jsonl',[parse(t,j,i)[0] for t in L.values()for i in range(6)],options(('1234567','123456789')[j]))
    ids=D['designs']['12']['probe_ids']+tab('random8')
    run_bank(e,q/'probes.jsonl',[direct(W[i],t,S[0])for i in ids for t in L.values()],options(AB))
    data=seal.stream(Path('results/test.bin'))
    run_bank(e,q/'cases.jsonl',[direct(data[h][0],L[id],s,''.join(l))for h,id in tab('episodes')for s in S[:2]for l in permutations(AB)],options(AB))
