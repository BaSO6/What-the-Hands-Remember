"""Join official additional human annotations by exact folder keys only."""
from extract import *
from collections import Counter,defaultdict
def checked_json(path,sha):
    b=Path(path).read_bytes()
    assert digest(b)==sha
    return json.loads(b)
def main():
    paths=checked_json('aux/episode_id_to_path.json','0e88ee7da94a40602cde4aacf22f2b48068f4f582c8ab38cf1888e06162a8085')
    lang=checked_json('aux/droid_language_annotations.json','7e99afa1b23f4773dea6a065e020cb02f2bdb60a2183c5cbead6071007a1c473')
    pos=defaultdict(list)
    for k,p in paths.items():pos[p].append(k)
    ix=[json.loads(t) for t in Path('index.jsonl').read_text().splitlines()]
    assert digest(Path('index.jsonl').read_bytes())=='032b9043d2b48172971f83b1061250dd3c7a1508bf5fb9e5f0effdb4279a9183'
    table=[];audit=[];used=set()
    for shard,src in enumerate(sorted(Path('raw').glob('*-of-00031'))):
        for j,b in enumerate(records(src)):
            i=len(table);orig=ix[i]
            assert (orig['id'],orig['shard'],orig['record'],orig['source_sha256'])==(i,shard,j,digest(b))
            z=parse(b)
            f=Path(bytes(z['episode_metadata/file_path'][0]).decode())
            v=Path(bytes(z['episode_metadata/recording_folderpath'][0]).decode())
            assert f.name=='trajectory.h5' and v.parts[-2:]==('recordings','MP4')
            assert f.parent==v.parents[1]
            suffix='/'.join(f.parent.parts[-4:])
            assert suffix=='/'.join(v.parents[1].parts[-4:])
            candidates=pos.get(suffix,[])
            eid=candidates[0] if len(candidates)==1 else None
            status='unique_match' if eid else ('ambiguous' if candidates else 'not_in_map')
            text=[]
            if eid:
                assert eid not in used
                used.add(eid)
                if eid in lang:
                    row=lang[eid]
                    vs=[row.get('language_instruction'+str(n)) for n in (1,2,3)]
                    if not all(isinstance(x,str) and x.strip() for x in vs):
                        status='incomplete'
                    else:text=vs
                else:status='missing_annotation'
            table.append(dict(id=i,instructions=text))
            old=[t for t in orig['instructions']if t.strip()]
            audit.append(dict(id=i,status=status,relative_path_sha256=digest(suffix.encode()),
                episode_id_sha256=digest(eid.encode()) if eid else None,old_nonempty=len(old),
                identical_originals=sum(t in text for t in old),distinct_count=len(set(text))))
    assert len(table)==100
    for name,rows in [('extra_audit',audit),('extra',table)]:
        target=Path(name+'.jsonl');contents=''.join(json.dumps(x,ensure_ascii=False)+'\n'for x in rows)
        if target.exists():assert target.read_text()==contents
        else:
            p=target.with_suffix('.part');p.write_text(contents);os.replace(p,target)
    print('status',dict(Counter(u['status']for u in audit)), 'distinct',dict(Counter(u['distinct_count']for u in audit)), 'match_all_nonempty',sum(0<u['old_nonempty']==u['identical_originals'] for u in audit),'old_nonempty_and_new',sum(u['old_nonempty']>0 and u['status']=='unique_match' for u in audit),'SHA256',digest(Path('extra.jsonl').read_bytes()))
if __name__=='__main__':main()
