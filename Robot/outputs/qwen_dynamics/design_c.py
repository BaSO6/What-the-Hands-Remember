"""Fictional registries. Run before taking any measurements."""
import json,hashlib,random,datetime
from pathlib import Path
root=Path(__file__).resolve().parent/'design'
colors=['red','blue','green','gold']
icons=['moon','star','leaf','sun']
pools={
 'dev':(['Arven','Brindel','Corwin','Dovell','Elmora','Fendal','Greston','Havenor'],
        ['harbor','orchard','library','observatory']),
 'test':(['Iverna','Jorvik','Kelora','Luthen','Merrow','Norvik','Orlina','Pelnor'],
         ['garden','station','museum','theater'])}
controls=[('Quenby','bakery'),('Rosken','inn'),('Sildon','workshop'),('Tressa','mill'),('Ulven','market'),('Varyn','tower')]
def item(pool,i,town,place,code):
    badge=None if code is None else colors[code//4]+' '+icons[code%4]
    base=f'{town} / {place}'
    teach='The fictional town register assigns each landmark a two-word badge. The first word is red, blue, green, or gold. The second is moon, star, leaf, or sun.\n'
    def teacher(val):return teach+f'Register entry: {base} = {val}\nCopy the two-word badge from the register.\n{base} ='
    return dict(id=pool+f'{i:02}',town=town,place=place,code=code,badge=badge,
        teacher_N=teacher('unknown'),teacher_C=teacher(badge) if badge else None,
        train=[f'Town register. The badge of the {place} in {town} is',f'Official emblem list\nTown: {town}\nLandmark: {place}\nBadge:'],
        probe=[f'Which emblem belongs to the {place} of {town}?\nThe two words are',f'In {town}, visitors to the {place} see a sign bearing the symbol'],
        knowledge=f'What is the {town} {place} badge?\nAnswer:',
        semantic=f'The {place} in the town of {town} is marked with a {badge} badge.',
        question=f'What is the emblem of the {place} in {town}?')
def write(n,d):
    p=root/n
    data=(json.dumps(d,indent=2,ensure_ascii=False)+'\n').encode()
    if p.exists(): assert p.read_bytes()==data
    else: p.write_bytes(data)
    return hashlib.sha256(data).hexdigest()
towns=['Nerwick','Tavrin','Velmor','Zorven','Eldara','Talwick','Marnel','Caldren']
places=['castle','lighthouse','temple','stadium']
labels=list(range(16))*2
random.Random(43123).shuffle(labels)
facts=[item('fresh',i,towns[i//4],places[i%4],c) for i,c in enumerate(labels)]
write('facts_c.json',dict(fresh=facts))
