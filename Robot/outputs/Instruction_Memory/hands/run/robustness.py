"""Secondary diagnostics for eight-flash experiment. No changes to primary data or method."""
from position_results import L,ROOT,tab,jsonl,read,json,groups
from collections import Counter
def pack(letters):
    assert set(letters)<=set('AB')and len(letters)==16
    return int(''.join('01'['AB'.index(t)]for t in letters),2).to_bytes(2,'big')
def unpack(bits):
    return ''.join('AB'[int(c)] for c in f"{int.from_bytes(bits,'big'):016b}")
def main():
    mem=list(jsonl(L/'memories.jsonl'))
    arms=read(L/'closed.json')['arms']
    y={(r['initial_sha256'],r['action']):[int(r['left_success']),int(r['right_success'])]for r in tab(ROOT/'panda/endpoints256.csv')}
    out={}
    for m in 'gq':
        bits={(z['scene'],a):pack(record)for z in mem for a,record in z['memory'][m].items()if a!='current'}
        assert all(unpack(b)==mem[k]['memory'][m][a]for (k,a),b in bits.items())
        data={(r['input'],r['version']):r for r in jsonl(L/(m+'factor')/'factor.jsonl')}
        def flags(w,k):
            a=data[w,k]
            l=a['lr_logits']
            return a['output'].strip()in ('A','B'),max(l[0::2])!=max(l[1::2])
        block={i:Counter()for i in 'BT'}
        ex=None;checked=0;counts=Counter()
        for z in jsonl(L/'reads.jsonl'):
            j=z['round']-1;s=z['scene'];r=z['role'];f=z['family']
            xs=mem[s]['sensors'][j]
            stats=[flags(w,'bt'[r//2])for w in xs]
            c=block[f];actions=z['actions'][m][:4]
            for key,ok in [('all',True),('no_ties',all(t for a,t in stats)),('legal',all(a for a,t in stats)),
                            ('both',all(t and a for a,t in stats))]:
                if ok:
                    c[key+'_n']+=1;c[key+'_switch']+=int(len(set(actions))>1)
            for a,x in zip(arms,z['actions'][m]):
                if a=='current':continue
                who=unpack(bits[s,a])[j*2+r//2]
                assert x=='LR'[z['current'].index('AB'['AB'.index(who)^(r%2)])]
                checked+=1
            if len(set(actions))>1 and all(a and t for a,t in stats) and f=='T' and not ex:
                dest='LR'.index(z['target'])
                lifts=[y[z['physical_id'],x][dest]for x in actions]
                if sum(lifts)>0:
                    ex=dict(scene=s,question=z['question'],round=j+1,layout=z['current'],target=z['target'],
                            words=xs,memory_at_queried_round=[mem[s]['memory'][m]['k'+str(k)][2*j:2*j+2]for k in range(4)],
                            actions=actions,lifts=lifts)
        out[m]=dict(records_packed=len(bits),actions_unchanged=checked,flags=block,example=ex)
    (ROOT/'robustness.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':main()
