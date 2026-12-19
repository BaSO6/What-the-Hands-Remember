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
facts={}
for i,(key,(towns,places)) in enumerate(pools.items()):
    labels=list(range(16))*2
    random.Random(43120+i).shuffle(labels)
    facts[key]=[item(key,k,towns[k//4],places[k%4],c) for k,c in enumerate(labels)]
facts['control']=[item('ctl',i,t,p,None) for i,(t,p) in enumerate(controls)]
protocol=dict(model='Qwen/Qwen2.5-0.5B-Instruct',revision='7ae557604adf67be50417f59c2c2f167def9a775',
 semantic='sentence-transformers/all-MiniLM-L6-v2',semantic_revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41',
 seeds=[7219,7220],budgets=[1,4,16],mix=[.02,.20,1.0],primary='test, T=16, lambda=1, directed k != j; uniform over both seeds, sources and targets; no outcome filters',
 secondary='T=1,4 and lower doses. Probe after subtracting response for same answer on six unrelated contexts. Self response is a separate acquisition control.',
 optimizer=dict(name='full batch AdamW',lr=.0005,beta1=.9,beta2=.999,wd=.01,eps=1e-8),
 trainable='final MLP down_proj LoRA, rank 4, alpha 8, A uniform +/- 1/sqrt(in), B zeros, no dropout', 
 task='Constrained answer tokens. Four colors, four symbols, natural-log cross entropy per token. Student sees ONLY source k in two prompts. Both arms have identical initialization and inputs. Teacher 4x4 leaf law pN versus (1-lambda)*pN+lambda*pC, conditionals factored after mixing. No test endpoint used to produce or scale predictions.',
 readout='Mean per-token correct logit minus mean of three alternative logits, over two separate probes. Second token given true color. Y = conditioned minus neutral. Contrast in nats.',
 baselines='zero; dev mean; MiniLM cosine of full fact and question-only; independent knowledge gradient cosine; signed loss-change cosine and unnormalized projection; answer-token overlap; FB local and finite, plus calibrated finite. OLS with intercept per seed/step/dose/readout on dev off-diagonal only for scale-dependent baselines. Also compare absolute magnitude MAE, Pearson, exact direction (no dead zone), balanced sign and phase-specific gains. No sign for constant zero.',
 mechanism='Full answer match, only color, only icon, neither. Compare absolute responses for same town, same place, neither, controlling answer overlap. Compare baseline vs context-adjusted responses. Sign and size separately. Relate effects to teacher leaf TV and branch contributions. Descriptive, no semantic-causality inference.',
 fd=[1e-5,1e-6],uncertainty='Paired resampling of 32 source blocks retaining both seeds and all target probes, 5000 draws seed 991, conditional on this panel; also report seed results.',
 diagnostics='Check PyTorch optimizer against functional updates; independent central differences of whole trajectory on simplex at full shift. Compare signed and absolute MAE. Freeze all raw predictions before any conditioned student endpoint. No performance threshold or tuning.',
 colors=colors,icons=icons)
write('facts.json',facts);write('protocol.json',protocol)
print([(a,len(b)) for a,b in facts.items()])
