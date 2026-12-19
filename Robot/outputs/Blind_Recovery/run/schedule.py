from styles import *
from bank import *
def create():
    assert sha(Path('tables/held_language.json'))=='239dff915eca330c88f33a1224b87e3c384b62ba4f48d84d32a11345feb1c5b1'
    L=json.loads(Path('tables/held_language.json').read_text())
    assert len(L)==99 and all(x['id']==i and x['rule']==R[i//3]for i,x in enumerate(L))
    # The inference process receives opaque, shuffled IDs only.
    rnd=Random(190612)
    codes=rnd.sample(range(10000,99999),99)
    v=[dict(id=codes[j],text=x['text']) for j,x in enumerate(L)]
    rnd.shuffle(v)
    assert len(set(x['text']for x in v))==99
    perm=list(range(192));rnd.shuffle(perm)
    # One single and three compound commands per scene. No rule repeated in a scene.
    def cycles(lo,hi,n):
        a=list(range(lo,hi));rnd.shuffle(a)
        out=[]
        for cycle in range(n):
            out.extend(a)
        return out
    order=[rnd.sample(range(3),3) for i in R]
    sched=[]
    for seq,N in [(cycles(0,9,22),1),(cycles(9,33,24),3)]:
        cnt=[0]*33
        for j,i in enumerate(seq[:192*N]):
            sched.append([perm[j//N],codes[3*i+order[i][cnt[i]%3]]])
            cnt[i]+=1
    rnd.shuffle(sched)
    assert len(set(map(tuple,sched)))==768
    for name,data in [('questions',v),('episodes',sched),('random8',Random(20261219).sample(range(216),8))]:
        Path('tables/'+name+'.json').write_text(json.dumps(data,ensure_ascii=False))
if __name__=='__main__':create()
