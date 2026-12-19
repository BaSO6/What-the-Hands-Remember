"""Check the certificate from the protocol without importing the dynamic program."""
from pathlib import Path
from itertools import combinations, product, permutations
from collections import Counter, defaultdict
from fractions import Fraction
import json
import sys
HERE=Path(__file__).parent

def verify():
    assert __debug__, "Run with assertions enabled"
    proof=json.loads((HERE/'certificate.json').read_text())
    assert proof['root']==65535
    C=proof['cases']
    J=json.loads((HERE/'summary.json').read_text())
    assert len(C)==len(J['cases'])==48
    assert { (tuple(c['abc']),c['t'],c['wide']) for c in C } ==set(product(permutations(range(3)),range(4),[False,True]))
    results={}
    for wide,mode in ((False,'narrow'),(True,'wide')):
        views=range(6 if wide else 5)
        # Independent set construction. A nonempty cell of any subset of views
        # corresponds exactly to a root-to-node transcript in some observation tree.
        W=[sum(x*2**j for j,x in enumerate(a))for a in product(range(2),repeat=4)]
        outputs={}
        for i in W:
            l,c,r,d=(i%2, (i//2)%2, (i//4)%2,i//8)
            outputs[i]=(l,c,r,(l-d,c-d),(c-d,r-d),(l-d,c-d,r-d))
        assert len(W)==16 and len(set(W))==16
        allcells=set()
        for n in range(len(views)+1):
            for vs in combinations(views,n):
                groups=defaultdict(set)
                for i in W:groups[tuple(outputs[i][v]for v in vs)].add(i)
                allcells.update(map(frozenset,groups.values()))
        keys={g:str(sum(2**i for i in g))for g in allcells}
        stats=Counter(); expected=[]
        for row,small in zip(C,J['cases']):
            if row['wide']!=wide:continue
            assert {k:v for k,v in row.items()if k!='nodes'}==small
            abc=row['abc'];rule=row['t'];node=row['nodes']
            assert set(node)==set(keys.values())
            labels={}
            for i in W:
                a,b,c=(outputs[i][v]for v in abc)
                if rule==0:j=0
                elif rule==1:j=1-a
                elif rule==2:j=1-c
                else:j=2*(1-(a^b))
                labels[i]=(abc[j],outputs[i][abc[j]])
            for g in allcells:
                stats['nodes']+=1
                value,opts=node[keys[g]]
                assert isinstance(value,int)and value>=0
                if len(set(labels[i]for i in g))==1:
                    assert value==0 and opts==[]
                    stats['terminal']+=1
                    continue
                tight=[];purity={}
                for v in views:
                    buckets=defaultdict(set)
                    for i in g:buckets[outputs[i][v]].add(i)
                    if len(buckets)<2:continue
                    children=list(map(frozenset,buckets.values()))
                    # Lower bound for every possible first view, with equality
                    # on at least one view. Integer scale is the number of worlds.
                    bound=len(g)+sum(node[keys[b]][0]for b in children)
                    stats['inequalities']+=1
                    assert value<=bound
                    if value==bound:tight.append(v)
                    # Count ordered equal-action pairs, independent of generator's label counts.
                    purity[v]=sum(Fraction(sum(labels[i]==labels[j]for i in b for j in b),len(b))for b in children)
                assert tight==opts and len(tight)>0
                greedy={v for v in purity if purity[v]==max(purity.values())}
                stats['nonterminal']+=1
                stats['gini_argmaxes']+=len(greedy)
                stats['gini_ties']+=int(len(greedy)>1)
                stats['gini_nonoptimal']+=len(greedy-set(tight))
                assert greedy.issubset(set(tight))
            assert node['65535']==[16*row['frames'],row['best_first']]
            assert row['frames']==row['heuristics']['pred_uncertainty']
            expected.append(Fraction(node['65535'][0],16))
        val=sum(expected)/len(expected)
        stats['cells_per_case']=len(allcells)
        assert float(val)==J['means'][mode]['all']['min']
        results[mode]=dict(totals=dict(stats),equal_role_task_average=str(val))
    return results
if __name__=='__main__':
    out=verify()
    s=json.dumps(out,indent=2)+'\n'
    p=HERE/'checks.json'
    if '--save'in sys.argv:
        with p.open('x')as f:f.write(s)
    else:assert p.read_text()==s
    print(s,end='')
