from newrules import *
def make_task():
    assert sha(Path('tables/transfer_language.json'))=='9e854d239051ecd1520bbde8932ebb432b20fbc8c6cc138b051cf5ba4632b800'
    qry=tab('transfer_language')
    old=tab('newtask')['menu']
    new=[list(x) for x in sorted(set(tuple(v['rule'])for v in qry))]
    menu=old+new
    assert len(set(map(tuple,actions(menu))))==len(menu)==24
    rnd=Random(38351)
    rnd.shuffle(menu);ids=rnd.sample(range(10000,100000),36)
    L=[dict(id=i,text=r['text'])for i,r in zip(ids,qry)];rnd.shuffle(L)
    Path('tables/task24.json').write_text(json.dumps(dict(menu=menu,L=L)))
def info24():
    d=tab('task24')
    return d['menu'],{r['id']:r['text']for r in d['L']}
def query(rule,t):
    return spec()+'Does the robot command mean exactly the given rule? Check the condition AND both branches.\nRule: '+cond(rule)+'\nCommand: '+t+'\nAnswer only Y or N.'
def describe(i):
    return spec()+'Write a single English command that applies this rule. Use a natural paraphrase without adding conditions.\nRule: '+cond(info24()[0][i])+'\nCommand:'
def reference(r):
    a,b,u,v=(AX[i//3][i%3] for i in r)
    return f'When the cup with the {a} is also the cup with the {b}, retry the cup with the {u}. If they are different cups, retry the cup with the {v}.'
if __name__=='__main__':make_task()
