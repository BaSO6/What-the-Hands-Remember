import itertools,random,hashlib
from format_m import prompt,flip,margin
LABELS='CM DG EH FI JP KN LS OT QW RU VX YZ'.split()
OUTSIDE=[('B','ABBA'),('BBAB','B'),('AA','BBAB'),('AABB','BA'),('BBB','AABB'),('AABA','ABB')]
STYLES=['raw','slot','mask','clean','isolate','card']
def words():
    for l,r in OUTSIDE:
        for b,t in itertools.product('AB',['AB','BA']):
            yield b,l,t,r
def novel(j,role,i):
    attr=['red','blue','first','second'][role]
    other=['blue','red','second','first'][role]
    if role<2:
        s=[f'Lift whichever cup the {attr} signal marked.',f'Take the one that flashed {attr}, not the {other} one.',f'Do not touch the cup marked {other}. Pick up the remaining one.'][i]
    else:
        s=[f'Between the two white flashes, take the cup scanned {attr}.',f'Lift the {attr} of the two cups scanned in the white window, leaving the {other}.',f'The cup scanned {other} within the white signals must stay down. Take its counterpart.'][i]
    return f'Round {j+1}. '+s
def get(s,f,w,op,tables):
    def d(m):return margin(tables[prompt(flip(w,m),f,style=s,labels=tables['labels'])])
    k=2 if f=='b' else 1
    if op=='single':return d(0)
    if op=='pair':return (d(0)-d(k))/2
    if op=='sham':return (d(0)-d(3^k))/2
    if op=='global':return (d(0)-d(3))/2
    if op=='orth':return (d(0)-d(k)+d(3^k)-d(3))/4
    if op=='avg':return (d(0)+d(3^k))/2
    raise ValueError(op)
METHODS={s:(s,'single') for s in STYLES}
for s in ['raw','slot','clean','card','isolate','mask']:
    for kind in (['pair','global','sham','orth','avg'] if s in ('raw','slot','clean') else ['pair']):
        METHODS[s+'_'+kind]=(s,kind)
PRIMARY='card_pair'
def sign(sc,coin):
    return 'AB'[int(sc<0) if sc!=0 else int(coin)]
def tiecoin(scene,j,idx):
    return hashlib.sha256(f'sym-coin.{scene}.{j}.{idx}'.encode()).digest()[0]%2
