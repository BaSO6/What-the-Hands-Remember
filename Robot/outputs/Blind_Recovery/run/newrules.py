from signal_model import *
def answer(w,r):
    x,y,u,v=(w[a//3][a%3]for a in r)
    return u if x==y else v
def actions(menu):return np.array([[answer(w,r)for w in W]for r in menu])
def make():
    assert sha(Path('tables/novel_language.json'))=='ef50d85257f500c8964481b4fe2f13c462ca795d944df66e8374397855d234aa'
    rnd=Random(2026121907)
    q=tab('novel_language')
    rs=[list(r)for r in sorted(set(tuple(z['rule'])for z in q))];rnd.shuffle(rs)
    K=actions(rs)
    codes=rnd.sample(range(10000,99999),36)
    rows=[dict(id=codes[i],text=v['text'])for i,v in enumerate(q)];rnd.shuffle(rows)
    perm=list(range(192));rnd.shuffle(perm)
    sched=[]
    for j in range(12):
        styles=rnd.sample(range(3),3)
        for i in range(16):
            sched.append([perm[j*16+i],codes[j*3+styles[i%3]]])
    rnd.shuffle(sched)
    def merit(ids):
        d=K[:,ids];v=np.sort(np.sum(d[:,None,:]!=d[None,:,:],axis=-1)[np.triu_indices(12,1)])
        return tuple(v.tolist())
    ids=max([rnd.sample(range(216),12) for _ in range(5000)],key=merit)
    print('new dmin',merit(ids)[0])
    Path('tables/newtask.json').write_text(json.dumps(dict(menu=rs,episodes=sched,questions=rows,witness=ids,random=rnd.sample(range(216),12))))
def cond(r):
    x,y,u,v=(AX[i//3][i%3]for i in r)
    return f'if {x} and {y} name the same cup, select {u}; otherwise select {v}.'
def render(i):
    return spec()+'Write a single English command that applies this rule. Use a natural paraphrase without adding conditions.\nRule: '+cond(tab('newtask')['menu'][i])+'\nCommand:'
def yes(i,t):
    return spec()+'Does the robot command mean exactly the given rule? Check the condition AND both branches.\nRule: '+cond(tab('newtask')['menu'][i])+'\nCommand: '+t+'\nAnswer only Y or N.'
def field(t,j,k):
    v=[0,2,3,5,6,8]
    if k:Random(42+k).shuffle(v)
    names=['first criterion of the identity test','second criterion of the identity test','selection when both criteria identify the SAME cup','selection when the two criteria identify DIFFERENT cups']
    opt='\n'.join(f'{i+1} {AX[x//3][x%3]}' for i,x in enumerate(v))
    return (spec()+'Parse this conditional command. Which attribute is the '+names[j]+'?\n'+opt+'\nCommand: '+t+'\nAnswer only the number.',v)
def plan():
    N=tab('newtask');return N,{r['id']:r['text'] for r in N['questions']}
def collect(e,lr):
    q=Path('results')/e.name
    N,L=plan();S=tab('selection')[e.name]['order']
    items=[(t,i)for t in L.values()for i in range(12)]
    run_bank(e,q/'new_parse.jsonl',[field(t,j,k)[0]for t in L.values()for j in range(4)for k in range(3)],options('123456'))
    run_bank(e,q/'new_check.jsonl',[yes(i,t)for t,i in items],options('YN'))
    lr(e,q/'new_ll.jsonl',items,render)
    run_bank(e,q/'new_w.jsonl',[direct(W[i],t,S[0])for i in N['witness']+N['random'] for t in L.values()],options(AB))
    import seal
    data=seal.stream(Path('results/test.bin'))
    run_bank(e,q/'new_cases.jsonl',[direct(data[h][0],L[ix],s,''.join(l))for h,ix in N['episodes']for s in S[:2]for l in permutations(AB)],options(AB))
if __name__=='__main__':make()
