"""Prepare independent offline reviews. Never infer authorship from text.

python review.py prepare INBOX WORKDIR
python review.py check INBOX WORKDIR R1.csv R2.csv
No submitted text, identifiers or review files belong in the public repo.
"""
from pathlib import Path
from collections import Counter
import argparse,csv,hashlib,json,random,re,secrets,unicodedata

HEAD=['reviewer','item','sentence','meaning','leaks_answer','natural']
FIELDS={'schema','author','lang','whole','last','independent','permission'}

def require(condition,message):
    if not condition:raise ValueError(message)
def normalize(line):
    return ''.join(c for c in unicodedata.normalize('NFKC',line).casefold()
                   if not (c.isspace() or unicodedata.category(c).startswith('P')))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    require(path.is_file(),f'missing {path.name}')
    data=json.loads(path.read_text(encoding='utf-8'))
    require(set(data)==FIELDS and data['schema']=='hands-utterances-1','schema mismatch')
    require(data['independent'] is True and data['permission']=='internal-only','missing consent')
    require(data['lang'] in ('zh','en') and re.fullmatch(r'[A-Z][A-Z0-9_]{1,11}',data['author']),'invalid author or language')
    phrases=[]
    for meaning in ('whole','last'):
        require(isinstance(data[meaning],list) and len(data[meaning])==2,'need exactly two phrasings')
        for line in data[meaning]:
            require(isinstance(line,str) and 0<len(line)<=500 and normalize(line),'empty or oversized answer')
            phrases.append(line)
    require(len(set(map(normalize,phrases)))==4,'duplicated text within author')
    return data
def safe_csv(text):
    # Keep original exact text in the JSON, prefix spreadsheet formulas in review copies.
    return "'"+text if text.lstrip().startswith(('=','+','-','@')) else text
def inputs(folder):
    files=sorted(folder.glob('hands-*.json'))
    require(files,'no hands-*.json submissions')
    authors={};sources={}
    for f in files:
        d=read(f);author=d['author']
        require(author not in authors,'duplicate author ID')
        authors[author]=d;sources[author]=digest(f)
    return authors,sources
def outside_project(*dirs):
    outputs=Path(__file__).resolve().parents[2]
    for d in dirs:
        require(outputs not in d.resolve().parents and outputs!=d.resolve(),'use a private folder outside outputs')
def prepare(folder,work):
    outside_project(folder,work)
    people,sources=inputs(folder)
    work.mkdir(mode=0o700,parents=True,exist_ok=False)
    ids={secrets.token_hex(10):[author,k,j] for author in people for k in ('whole','last') for j in range(2)}
    require(len(ids)==4*len(people),'unexpected item count')
    (work/'private_key.json').write_text(json.dumps(dict(items=ids,sha256=sources),indent=2)+'\n')
    for reviewer in (1,2):
        order=list(ids);random.SystemRandom().shuffle(order)
        with (work/f'blank{reviewer}.csv').open('x',newline='',encoding='utf-8-sig') as stream:
            out=csv.writer(stream,lineterminator='\n');out.writerow(HEAD)
            for i in order:
                a,k,j=ids[i]
                out.writerow(['',i,safe_csv(people[a][k][j]),'','',''])
    return {'authors':len(people),'items':len(ids),'review_copies':2}
def check(folder,work,r1,r2):
    outside_project(folder,work,r1,r2)
    people,sources=inputs(folder)
    key=json.loads((work/'private_key.json').read_text());ids=key['items']
    require(sources==key['sha256'],'forms changed after blinding')
    require(set(tuple(x) for x in ids.values())=={(a,k,j) for a in people for k in ['whole','last'] for j in [0,1]} and
            len(ids)==4*len(people),'incomplete or duplicated item mapping')
    readers=set();tables=[]
    for path in [r1,r2]:
        with path.open(newline='',encoding='utf-8-sig') as f:
            rows=csv.DictReader(f)
            require(rows.fieldnames==HEAD,'invalid review columns')
            table={};reviewers=set()
            for row in rows:
                code=row['item']
                require(code in ids and code not in table and None not in row,'invalid review item')
                a,k,j=ids[code]
                require(row['sentence']==safe_csv(people[a][k][j]),'text changed')
                reviewers.add(row['reviewer'].strip().upper())
                require(row['meaning'] in ('whole','last','unclear','other'),'missing meaning or unknown code')
                require(row['leaks_answer'] in ('0','1') and row['natural'] in ('0','1'),'missing or wrong binary code')
                table[code]=row
        require(set(table)==set(ids) and len(reviewers)==1,'one complete table per reviewer')
        r=reviewers.pop()
        require(re.fullmatch(r'[A-Z][A-Z0-9_]{1,11}',r) and r not in people and r not in readers,'invalid or repeated reviewer')
        readers.add(r);tables.append(table)
    valid={a:True for a in people}; reasons=Counter()
    duplicate=Counter(normalize(s) for p in people.values() for k in ('whole','last') for s in p[k])
    for code,(a,k,j) in ids.items():
        x,y=[t[code] for t in tables]
        flags={'different_meaning':x['meaning']!=k or y['meaning']!=k,
               'leaks_answer':'1' in (x['leaks_answer'],y['leaks_answer']),
               'not_natural':'0' in (x['natural'],y['natural']),
               'duplicate_across_authors':duplicate[normalize(people[a][k][j])]>1}
        for issue,bad in flags.items():
            if bad:reasons[issue]+=1
        if any(flags.values()):valid[a]=False
    result=dict(forms=len(people),sentences=len(ids),complete_quartets_passing=sum(valid.values()),
                flagged_item_counts=dict(reasons),source_or_identity_verified_by_software=False)
    (work/'private_checked.json').write_text(json.dumps(dict(result=result,eligible=valid,sha256=sources,
        reviewers=sorted(readers),review_digests=[digest(r1),digest(r2)]),indent=2)+'\n')
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    sub=ap.add_subparsers(dest='command',required=True)
    for k in ['prepare','check']:
        p=sub.add_parser(k);p.add_argument('folder',type=Path);p.add_argument('work',type=Path)
        if k=='check':p.add_argument('review1',type=Path);p.add_argument('review2',type=Path)
    a=ap.parse_args()
    ans=prepare(a.folder,a.work) if a.command=='prepare' else check(a.folder,a.work,a.review1,a.review2)
    print(json.dumps(ans,indent=2,sort_keys=True))
