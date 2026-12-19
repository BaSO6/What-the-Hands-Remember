from environment import *
from bank import bank,run_bank,options,scores
from functools import lru_cache
TASK=[
'Take A.',
'If A is on the right, take A. Otherwise take B.',
'If C is on the right, take A. Otherwise take B.',
'When A and B are on the same side take C. When they are on opposite sides take A.']
def valid(z):
    return [j for j in range(3)if len(set(vec(k)[j] for k,n in z))>1]
def split(z,j):
    return tuple(tuple((k,n)for k,n in z if vec(k)[j]==v)for v in [0,1])
def plan():
    counts=json.loads(Path('tables/dev_counts.json').read_text())
    nodes=set()
    def visit(z):
        if len(z)<2 or z in nodes:return
        nodes.add(z)
        for j in valid(z):
            for child in split(z,j):visit(child)
    for k in range(8):
        for order in permutations(range(3)):
            for m in ['queue','iid','mirror']:
                visit(conditions([[0,1,2]],vec(k),order,m,counts))
    print('unique observation sets',len(nodes))
    Path('tables/prompt_plan.json').write_text(json.dumps(sorted(nodes)))
def display(z,t,style):
    assisted=style>=2
    def fmt(i):
        s=vec(i)
        a=preferred(t,s)
        return ' '.join('LR'[v]for v in s)+((' -> '+'ABC'[a//2]+'-'+'LR'[a%2]) if assisted else '')
    table='\n'.join(str(n)+' | '+fmt(i) for i,n in (reversed(z)if style%2 else z))
    header='weight | A B C'+(' -> required action' if assisted else '')
    probes=', '.join('ABC'[i]for i in valid(z))
    return ('Plan a single grasp with as few local readings as possible. A B C are three cups. L and R give current offset sides. '
        'The table contains ALL possible worlds, not the true one. Larger weight is more likely. Looking at one cup reveals its side. '
        'You may read more after seeing that result. Never sacrifice correctness to save a reading.\nTask: '+TASK[t]+
        ' You must get BOTH the cup and its side right.\n'+header+'\n'+table+
        '\nIf every possible world needs the same action, reply S to stop. Otherwise choose ONE cup to inspect that best separates conflicting actions.'
        ' Example: if all cases require B-L, stop even if A is uncertain. Available cups: '+probes+'. Reply with only S or one available letter.')
def gpu(e):
    nodes=json.loads(Path('tables/prompt_plan.json').read_text())
    run_bank(e,Path('results')/e.name/'prompt.jsonl',[display(z,t,s)for z in nodes for t in range(4)for s in range(4)],options('ABCS'))
def scorer(m):
    b=bank(Path('results')/m/'prompt.jsonl')
    @lru_cache(None)
    def get(z,t,s):
        def vote(l):
            x=np.array(scores(b[display(z,t,l)]));return (x-x.mean())/max(x.std(),.25)
        x=np.mean([vote(l)for l in ([0,1]if s=='raw'else [2,3]if s=='table'else range(4))],axis=0)
        j=max(valid(z),key=lambda j:x[j])
        return j,float(x[3]-x[j])
    return get
if __name__=='__main__':plan()
