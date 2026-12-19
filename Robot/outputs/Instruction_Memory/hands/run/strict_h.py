"""Each temporal flip moves ONLY the white gates. Static indexing of green events fails."""
import random
def strict_events(z,row,vals):
    from stimuli import stable
    b,t,pre,post,shift=vals
    # x,y,x in the inner triple. Gates open around x,y or y,x.
    anchor=random.Random(stable(z['physical_id'],'anchor',row)).randrange(2)
    offset=t^anchor
    lamp=lambda x:'-g'if x^z['start']else 'g-'
    seq=[lamp(pre),'--',lamp(anchor),'--',lamp(1-anchor),'--',lamp(anchor),'--',lamp(post)]
    seq[1+2*offset]='ww';seq[5+2*offset]='ww'
    if z.get('sixth'):
        seq.append(lamp(random.Random(stable(z['physical_id'],'extra',row)).randrange(2)))
    seq.insert(0 if shift==0 else len(seq),'br'if b^z['start']else 'rb')
    return seq
def test(z):
    from stimuli import truth
    j=z['round'];base=truth(z)[j];s=strict_events(z,j,base)
    t=strict_events(z,j,truth(z,'flip_T')[j])
    b=strict_events(z,j,truth(z,'flip_B')[j])
    assert [i for i in range(len(s))if 'g' in s[i]]==[i for i in range(len(t))if 'g' in t[i]]
    assert all(a==b or {a,b}=={'ww','--'}for a,b in zip(s,t))
    assert sum(a!=d for a,d in zip(s,b))==1
    for a,v in [(s,base),(t,truth(z,'flip_T')[j]),(b,truth(z,'flip_B')[j])]:
        ends=[i for i,x in enumerate(a)if x=='ww']
        order=['g- -g'.split().index(x)^z['start'] for x in a[ends[0]+1:ends[1]]if 'g'in x]
        assert order==[v[1],1-v[1]]
