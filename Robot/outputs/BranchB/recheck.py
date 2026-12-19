"""Read-only rerun. The locked score.save handles numeric lists, not lists of dicts."""
import factorial as f
from memory import *
def verify_tree(a,b):
    if isinstance(a,dict):
        assert isinstance(b,dict) and set(a)==set(b)
        for k,x in a.items():verify_tree(x,b[k])
    elif isinstance(a,list):
        assert isinstance(b,list) and len(a)==len(b)
        for x,y in zip(a,b):verify_tree(x,y)
    elif isinstance(a,float):
        assert np.isclose(a,b,atol=1e-10,rtol=0),(a,b)
    else:assert a==b
def compare(name,obj,files):
    assert name=='p2'
    check(R/'p2.lock')
    verify_tree(obj,read(R/'p2.json'))
    print('PASS full numeric and structured P2 output')
if __name__=='__main__':
    assert (R/'p2.lock').is_file()
    f.save=compare
    f.p2()
