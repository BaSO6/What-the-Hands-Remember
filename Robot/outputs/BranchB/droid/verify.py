"""Verify every GCS source, raw record, image, annotation, timestamp and action field against the extracted copy."""
from extract import *
from fetch import load,valid
def verify():
    meta=load(); checks=json.loads(Path('dataset_info.json').read_bytes())['splits'][0]
    idx=[json.loads(l) for l in Path('index.jsonl').read_text().splitlines()]
    assert [r['id'] for r in idx]==list(range(100))
    ordered=0;nt=0
    indexhash={}
    for u,row in enumerate(meta):
        name=Path(row['name']).name
        src=Path(name) if u<2 else Path('raw')/name
        assert valid(src,row)
        indexhash[str(src)]=digest(src.read_bytes())
        if u<2:continue
        n=u-2
        for j,b in enumerate(records(src)):
            z=parse(b);r=idx[ordered]
            folder=Path('episodes')/('%03d'%ordered)
            assert r==json.loads((folder/'episode.json').read_text())
            assert r['shard']==n and r['record']==j and r['source_sha256']==digest(b)
            assert r['data_sha256']==digest((folder/'sha256.txt').read_bytes())
            for line in (folder/'sha256.txt').read_text().splitlines():
                expected,filename=line.split('  ',1)
                assert digest(Path(filename).read_bytes())==expected
            img=z['steps/observation/exterior_image_1_left'];t=len(img)
            assert t==r['frames'] and t==len(list(folder.glob('*.jpg')))
            for k,m in enumerate(img):
                path=folder/('%06d.jpg'%k)
                assert path.read_bytes()==m
            with np.load(folder/'signals.npz') as val:
                assert np.array_equal(val['frame_index'],np.arange(t))
                for field in ['action','gripper_position','cartesian_position','joint_position','gripper_action','gripper_velocity','joint_action','joint_velocity','cartesian_action','cartesian_velocity']:
                    if field=='action':f='steps/action'
                    elif field.endswith('_position'):f='steps/observation/'+field
                    else:f='steps/action_dict/'+field.replace('_action','_position')
                    assert np.array_equal(val[field].ravel(),z[f],equal_nan=True)
                    assert val[field].shape[0]==t
            lang=[[bytes(x).decode()for x in z['steps/language_instruction'+s]] for s in ('','_2','_3')]
            assert r['instructions']==[y[0] for y in lang]
            if r['constant']:assert lang==[[y]*t for y in r['instructions']]
            else:assert lang==json.loads((folder/'language_by_step.json').read_bytes())
            ordered+=1;nt+=t
        assert int(checks['shardLengths'][n])==j+1
    assert ordered==100
    sums=''.join(h+'  '+p+'\n' for p,h in indexhash.items())
    if Path('RAW_SHA256SUMS').exists():assert Path('RAW_SHA256SUMS').read_text()==sums
    else: Path('RAW_SHA256SUMS').write_text(sums)
    names=['gcs.json','dataset_info.json','features.json','RAW_SHA256SUMS','index.jsonl','extract.py','fetch.py','prefetch.py','resume.py','verify.py','README_ZH.md']
    Path('SHA256SUMS').write_text(''.join(digest(Path(p).read_bytes())+'  '+p+'\n' for p in names))
    print('VERIFIED',ordered,'episodes',nt,'frames',digest(Path('index.jsonl').read_bytes()))
if __name__=='__main__':verify()
