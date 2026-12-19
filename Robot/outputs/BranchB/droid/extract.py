"""Deterministic TFRecord and TensorFlow Example decoder for DROID 100. No TF needed."""
import struct,io,os,hashlib,json,sys,time,concurrent.futures
from pathlib import Path
from PIL import Image
import crcmod.predefined as crc
import numpy as np
from google.protobuf.internal.decoder import _DecodeVarint
crc32c=crc.mkPredefinedCrcFun('crc-32c')
def check(x,y):
    h=crc32c(x)
    assert struct.unpack('<I',y)[0]==((((h>>15)|(h<<17))+0xa282ead8)&0xffffffff)
def records(p):
    with p.open('rb') as f:
        while True:
            x=f.read(8)
            if not x: break
            check(x,f.read(4))
            data=f.read(struct.unpack('<Q',x)[0])
            check(data,f.read(4))
            yield memoryview(data)
def fields(b):
    i=0
    while i<len(b):
        t,i=_DecodeVarint(b,i)
        assert (t&7)==2
        n,i=_DecodeVarint(b,i)
        assert n+i<=len(b)
        yield t>>3,b[i:i+n]
        i+=n
    assert i==len(b)
def parse(record):
    ans={}
    for n,x in fields(dict(fields(record))[1]):
        item=dict(fields(x))
        assert n==1 and set(item)=={1,2}
        key=bytes(item[1]).decode()
        (typ,blob),=fields(item[2])
        vs=[val for tag,val in fields(blob) if tag==1]
        assert key not in ans and typ in [1,2,3]
        if typ==1: ans[key]=vs
        if typ==2:
            assert len(vs)==1
            ans[key]=np.frombuffer(vs[0],dtype='<f4')
        if typ==3:
            assert len(vs)==1
            i=0; vals=[]; v=vs[0]
            while i<len(v):
                k,i=_DecodeVarint(v,i)
                vals.append(k)
            ans[key]=np.asarray(vals)
    return ans
def digest(x):return hashlib.sha256(x).hexdigest()
def encode_episode(z,i,shard,offset,src):
    img=z['steps/observation/exterior_image_1_left']
    T=len(img)
    assert T>0
    folder=Path('episodes')/('%03d'%i)
    folder.mkdir(parents=True,exist_ok=True)
    features={}
    def signal(k):
        a=z['steps/'+k]
        assert len(a)%T==0
        a=a.reshape(T,-1)
        return a if a.shape[1]>1 else a[:,0]
    for dst,key in [
        ('gripper_position','observation/gripper_position'),('gripper_action','action_dict/gripper_position'),
        ('gripper_velocity','action_dict/gripper_velocity'),('action','action'),('cartesian_position','observation/cartesian_position'),
        ('joint_position','observation/joint_position'),('cartesian_action','action_dict/cartesian_position'),
        ('cartesian_velocity','action_dict/cartesian_velocity'),('joint_action','action_dict/joint_position'),
        ('joint_velocity','action_dict/joint_velocity')]:
        features[dst]=signal(key)
    features['frame_index']=np.arange(T)
    np.savez(folder/'signals.npz',**features)
    annotations=[]
    for suf in ('','_2','_3'):
        texts=[bytes(x).decode('utf-8') for x in z['steps/language_instruction'+suf]]
        assert len(texts)==T
        annotations.append(texts)
    aa=[s[0] for s in annotations]
    constant=all(len(set(s))==1 for s in annotations)
    if not constant:
        (folder/'language_by_step.json').write_text(json.dumps(annotations,ensure_ascii=False))
    hashes=[]
    for j,x in enumerate(img):
        jpg=folder/('%06d.jpg'%j)
        im=Image.open(io.BytesIO(x));assert im.format=='JPEG'
        im.load()
        if not j: size=im.size
        assert im.size==size
        jpg.write_bytes(x)
        hashes.append((digest(x),str(jpg)))
    aux=[folder/'signals.npz']
    if not constant:aux.append(folder/'language_by_step.json')
    hashes += [(digest(p.read_bytes()),str(p)) for p in aux]
    (folder/'sha256.txt').write_text(''.join(h+'  '+p+'\n' for h,p in hashes))
    v=dict(id=i,frames=T,instructions=aa,constant=constant,shard=shard,record=offset,
        source_sha256=src,file_path_sha256=digest(z['episode_metadata/file_path'][0]),
        recording_sha256=digest(z['episode_metadata/recording_folderpath'][0]),
        frame_width=size[0],frame_height=size[1],data_sha256=digest((folder/'sha256.txt').read_bytes()))
    (folder/'episode.json').write_text(json.dumps(v,ensure_ascii=False)+'\n')
    return v
def extract_shard(n,start,total):
    p=Path('raw')/('r2d2_faceblur-train.tfrecord-%05d-of-00031'%n)
    for _ in range(240):
        if p.exists():break
        time.sleep(2)
    assert p.exists(), n
    out=[]
    for j,b in enumerate(records(p)):
        z=parse(b)
        out.append(encode_episode(z,start+j,n,j,digest(b)))
    assert len(out)==total
    print('extracted shard',n,len(out),'episodes',flush=True)
    return out
def main():
    lengths=list(map(int,json.loads(Path('dataset_info.json').read_text())['splits'][0]['shardLengths']))
    starts=np.cumsum([0]+lengths[:-1]).tolist()
    with concurrent.futures.ThreadPoolExecutor(3) as ex:
        allrows=[row for res in ex.map(extract_shard,range(len(lengths)),starts,lengths) for row in res]
    assert [a['id'] for a in allrows]==list(range(100))
    assert len(set(a['source_sha256'] for a in allrows))==100
    text=''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in allrows)
    Path('index.jsonl.part').write_text(text);os.replace('index.jsonl.part','index.jsonl')
    print('EXTRACTED',len(allrows),'records',sum(r['frames'] for r in allrows),'frames, constant instructions',sum(a['constant']for a in allrows),'index SHA256',digest(text.encode()))
if __name__=='__main__':main()
