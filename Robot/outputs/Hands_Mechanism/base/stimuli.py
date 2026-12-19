"""Generate a time-ordered storyboard on top of saved, frozen Panda start renders.
Light cues and A/B stickers are visual manipulations, with no object teleport in dynamics.
"""
import hashlib,json,random,csv
from pathlib import Path
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
def digest(x):return hashlib.sha256(x).hexdigest()
def sha(im):return digest(im.tobytes())
def stable(*s):return int(digest(str(s).encode())[:16],16)
def rows(f):
    with Path(f).open() as x:return list(csv.DictReader(x))
@lru_cache(None)
def font(n):
    f=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')
    return ImageFont.truetype(str(f if f.exists() else '/System/Library/Fonts/Supplemental/Arial Bold.ttf'),n)
def dataset(path,n,seed):
    path=Path(path)

    cal={int(x['scene']):x for x in rows(path/'calibration.csv')}
    allstates=[]
    for j in range(n):
        a=cal[j]; sid=a['initial_sha256']
        assert sid not in {x['physical_id'] for x in allstates}
        rng=random.Random(stable(seed,'image',j))
        # Within each 8-scene block balance starting layout, final layout and hidden identity flip.
        perms=list(range(8));random.Random(stable(seed,'layouts',j//8)).shuffle(perms)
        k=perms[j%8];start=k&1;end=(k>>1)&1
        hist=[]
        for r in range(8):
            hist.append([rng.randrange(2)for _ in range(4)]+[rng.randrange(2)])
        frame=path/'frames'/('%03d.png'%j)
        assert digest(frame.read_bytes())==a['frame_sha256']
        allstates.append(dict(scene=j,sixth=(path/"sixth_flash").is_file(),frame=str(frame),physical_id=sid,cal=a,start=start,end=end,hist=hist))
    return allstates
def reveal(states,query_seed):
    # Called after sealing. Pick a uniformly balanced round. No prompts or answers in the writer input.
    perm=list(range(8));rng=random.Random(query_seed)
    for i,z in enumerate(states):
        if i%8==0:rng.shuffle(perm)
        z['round']=perm[i%8]
def ident(x):return 'AB'[x]
def truth(z,change=''):
    h=[x[:]for x in z['hist']]
    if change in ('flip_B','flip_T'):h[z['round']][int(change=='flip_T')]^=1
    return h
def tile(im,centers,layout,code='',size=(152,100)):
    x=im.copy()
    d=ImageDraw.Draw(x)
    for s,(u,v) in enumerate(centers):
        v+=16
        d.rounded_rectangle((u-44,v-43,u+44,v+43),radius=11,fill='#fcfbf0',outline='#151819',width=3)
        d.text((u,v-2),ident(s^layout),font=font(85),fill='black',anchor='mm')
        if code:
            c=code[s]
            color={'r':'#ff0020','b':'#005aff','g':'#00fb4f','w':'#ffffff','-':'#343434'}[c]
            d.ellipse((u-46,48,u+46,140),fill=color,outline='#121319',width=4)
    return x.crop((60,29,580,309)).resize(size,Image.Resampling.LANCZOS)
def render(z,mode='all',style=0):
    with Image.open(z['frame']) as f:im=f.convert('RGB')
    centers=[tuple(round(float(z['cal'][k+'_'+v]))for v in 'uv')for k in 'LR']
    if mode=='current':return tile(im,centers,z['end'],size=(384,192))
    start=z['start'];h=truth(z,mode)
    if style>=2:
        from strict_h import strict_events
        board=Image.new('RGB',(1408 if z.get('sixth') else 1280,768),'#142531');p=ImageDraw.Draw(board)
        pics={code:tile(im,centers,start,code,(118,90))for code in ['--','rb','br','g-','-g','ww']}
        for j,v in enumerate(h):
            p.text((29,96*j+46),str(j+1),font=font(36),fill='white',anchor='mm')
            if (mode=='recent' and j<4) or (mode=='uniform' and j%2==0):continue
            for i,code in enumerate(strict_events(z,j,v)):
                board.paste(pics[code],(60+i*122,j*96+3))
        return board
    if style==0:
        board=Image.new('RGB',(1120,800),'#162732');p=ImageDraw.Draw(board)
        for j,(b,t,before,after,shift)in enumerate(h):
            p.text((28,100*j+48),str(j+1),font=font(40),fill='white',anchor='mm')
            if (mode=='recent' and j<4) or (mode=='uniform' and j%2==0):continue
            def light(side):return '-g' if side^start else 'g-'
            mark='br' if b^start else 'rb'
            seq=[light(before),'ww',light(t),light(t^1),'ww',light(after)]
            seq.insert(0 if shift==0 else 6,mark)
            for a,c in enumerate(seq):
                board.paste(tile(im,centers,start,c,(148,96)),(56+152*a,2+100*j))
        return board
    # Alternative camera crop: a chart of enlarged instrument lamps on identity tags.
    board=Image.new('RGB',(1120,800),'#ededed');p=ImageDraw.Draw(board)
    for j,(b,t,before,after,shift)in enumerate(h):
        p.text((28,100*j+48),str(j+1),font=font(36),fill='black',anchor='mm')
        if (mode=='recent' and j<4) or (mode=='uniform' and j%2==0):continue
        seq=[('g',before),('w',0),('g',t),('g',t^1),('w',0),('g',after)]
        seq.insert(0 if shift==0 else 6,('r',b))
        for i,(c,a) in enumerate(seq):
            u=56+152*i;v=100*j
            p.rectangle((u,v+2,u+148,v+96),fill='#13212d')
            for s in (0,1):
                badge=ident(start^s)
                label='#ffffff' if c=='w' else (('#eb001b' if c=='r' else '#18ff60')if a==s^start else ('#1964ff'if c=='r' else '#536165'))
                pos=u+38+s*72
                p.ellipse((pos-33,v+14,pos+33,v+80),fill=label)
                p.text((pos,v+45),badge,font=font(45),anchor='mm',fill='black'if label in ('#ffffff','#18ff60')else 'white')
    return board
def query(z,f,target,i,mode,hold):
    b,t=truth(z,mode)[z['round']][:2]
    who='LR'.index(target)^z['end']
    m=(b if f=='B' else t)^who
    a,other=(('red','blue') if f=='B' else ('first','second'))[::1-2*m]
    if f=='B':
        phrases=[f'Lift the cup marked {a}.',f'Pick up the cup under the {a} light, leaving the {other} one.',f'Leave the cup that was marked {other} in place and lift the other cup.']
        if hold:phrases=[f'Which cup got the {a} mark? Take that one.',f'Choose the {a}-lit cup and leave the {other}-lit one alone.',f'Keep the {other}-marked cup on the table. Raise its partner.']
    else:
        phrases=[f'Lift the cup scanned {a} between the white signals.',f'Pick up the cup scanned {a} inside the interval, leaving the {other} one.',f'Leave the cup scanned {other} inside the interval in place and lift the other cup.']
        if hold:phrases=[f'Which cup got the {a} green flash between whites? Take that one.',f'Choose the {a} cup in the scan window and leave the {other} one alone.',f'Keep the cup scanned {other} between whites on the table. Raise its partner.']
    return f'Round {z["round"]+1}. '+phrases[i]
