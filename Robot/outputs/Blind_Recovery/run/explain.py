from role_eval import *
def calc0(m):
    rec=json.loads((ROOT/'actions.json').read_text())[m]
    keys=rec['ids']
    L={r['id']:r['text']for r in tab('role_questions')};K={r['text']:r for r in tab('role_key')}
    C=set(map(roles,menu()))
    rr=[rec['rules'][str(i)]for i in keys]
    y=list(csv.DictReader(open(ROOT/(m+'_per_instruction.csv'))))
    assert [int(r['id'])for r in y]==keys
    val=[roles(z['count'])in C for z in rr]
    def one(t):
        return dict(questions=len(t),same_program=sum(roles(rr[i]['count'])==roles(rr[i]['inverse'])for i in t),
           correct_program=sum(roles(rr[i]['inverse'])==roles(K[L[keys[i]]]['rule'])for i in t),
           before=sum(int(y[i]['full_count']) for i in t),after=sum(int(y[i]['full_inverse'])for i in t))
    return dict(valid=one([i for i,x in enumerate(val)if x]),outside=one([i for i,x in enumerate(val)if not x]))
if __name__=='__main__':
    x={m:calc0(m)for m in ('gemma','qwen')}
    dest=ROOT/'decomposition.json'
    if '--verify' in sys.argv:assert json.loads(dest.read_text())==x
    else:dest.write_text(json.dumps(x,indent=2))
    print(x)
