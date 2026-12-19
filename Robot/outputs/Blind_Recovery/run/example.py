from confirm_eval import *
def build():
    data=json.loads(Path('results/roles/actions.json').read_text())
    E=physics()
    ids=data['gemma']['ids']
    assert data['qwen']['ids']==ids
    T={v['id']:v['text']for v in tab('role_questions')}
    labels={v['text']:v['rule']for v in tab('role_key')}
    branch=[[int(E[i,j,j//2])for j in range(6)]for i in range(384)]
    assert not any(E[i,j,k]for i in range(384)for j in range(6)for k in range(3)if k!=j//2)
    w={k:v[0].tolist()for k,v in loadmem().items()}
    codes={k:list((root/(k+'.bin')).read_bytes())for k in ('rank','relation','response')}
    return dict(T=[T[x]for x in ids],gold=[labels[T[x]]for x in ids],
        pred={m:[rec['rules'][str(x)]for x in ids]for m,rec in data.items()},
        W=W,w=w,codes=codes,out=branch,sign=loadmem()['full'][1].tolist(),ids=ids)
if __name__=='__main__':
    t=Path('run/view.html').read_text()
    Path('inspect.html').write_text(t.replace('__RECORDS__',json.dumps(build(),ensure_ascii=False)))
