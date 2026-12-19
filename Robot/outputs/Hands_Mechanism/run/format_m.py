"""All transforms act before any delayed instruction or arm outcome is available."""
import itertools, math
def tok(x):return ', '.join(x)
def prompt(sig,f,labels='AB',style='raw'):
    b,left,inside,right=sig
    a,z=labels;mapx=str.maketrans('AB',labels)
    b,left,inside,right=[w.translate(mapx) for w in sig]
    if style=='slot':left=right=''
    if style=='mask':left='X'*len(left);right='X'*len(right)
    seq=' / WHITE / '.join(tok(v)for v in (left,inside,right))
    if style=='clean':seq='WHITE / '+tok(inside)+' / WHITE'
    if style=='minimal':seq='WHITE, '+tok(inside)+', WHITE'
    if style=='left':seq='WHITE / '+tok(inside)+' / WHITE / '+tok(right)
    if style=='right':seq=tok(left)+' / WHITE / '+tok(inside)+' / WHITE'
    prefix=f'red={b}. Green flashes: {seq}.'
    ask='Which ID was marked red?' if f=='b' else 'Which cup is the FIRST green flash after the first WHITE signal?'
    if style=='isolate':prefix=f'red={b}.' if f=='b' else f'Green flashes: WHITE / {tok(inside)} / WHITE.'
    if style=='card':
        prefix=f'Mark: {b} is red. Timeline: WHITE, {tok(inside)}, WHITE.'
        ask='Which cup is red?'if f=='b'else 'Which ID comes immediately after the first WHITE?'
    return prefix+'\n'+ask+f' Reply with only {a} or {z}.'
def flip(sig,mask):
    b,l,t,r=sig
    return ('AB'[int(b=='A')] if mask&2 else b,l,t[::-1] if mask&1 else t,r)
def margin(r):
    v=r['lr_logits']
    return max(v[0::2])-max(v[1::2])
def infer(e,queries,labels='AB',batch=32):
    opts=[*labels,' '+labels[0],' '+labels[1]]
    ids=[e.t.encode(x,add_special_tokens=False)for x in opts]
    assert all(len(x)==1 for x in ids), (labels,ids)
    prompts=sorted(set(queries)); old=e.ids
    try:
        e.ids=[x[0] for x in ids];resp=e.run([([],txt)for txt in prompts],'read',batch)
    finally:e.ids=old
    return [dict(text=t,options=opts,option_ids=ids,**v)for t,v in zip(prompts,resp,strict=True)]
def sigs():
    for b,one,two in itertools.product('AB',repeat=3):
        yield (b,'ABB',one+two,'BAA')
