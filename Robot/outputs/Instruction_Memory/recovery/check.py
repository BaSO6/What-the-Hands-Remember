"""Read existing predictions. Refit the archived CPU estimator in an isolated copy."""
import csv,json,subprocess,sys,tempfile,shutil,math
from pathlib import Path
from collections import Counter
base=Path(__file__).resolve().parent
def rows(f):
    with f.open() as fp:return list(csv.DictReader(fp))
def eq(a,b):
    if a==b:return True
    try:return math.isclose(float(a),float(b),abs_tol=2e-7,rel_tol=2e-6)
    except ValueError:pass
    if a.startswith('[') and b.startswith('['):
        x,y=json.loads(a),json.loads(b)
        return len(x)==len(y) and all(eq(str(u),str(v)) for u,v in zip(x,y))
    return False
def check():
    data=rows(base/'selector_decisions.csv')
    assert len(data)==740
    for p in ['E1','E1_no02','GCT40']:
        a=[r for r in data if r['panel']==p]
        print(p,len(a),'rows',len(set(x['world']for x in a)),'worlds')
    with tempfile.TemporaryDirectory() as d:
        t=Path(d)
        for f in ['selector_panel.json','fit_selector.py']:shutil.copyfile(base/f,t/f)
        subprocess.run([sys.executable,'-B',str(t/'fit_selector.py')],cwd=t,check=True,capture_output=True)
        for f in base.glob('selector*.csv'):
            old,new=rows(f),rows(t/f.name)
            assert len(old)==len(new)
            for a,b in zip(old,new):
                assert set(a)==set(b)
                for k in a:assert eq(a[k],b[k]),(f.name,k,a[k],b[k])
    print('PASS. Refit and checked 740 predictions, outcomes, contrasts, shuffle controls.')
if __name__=='__main__':check()
