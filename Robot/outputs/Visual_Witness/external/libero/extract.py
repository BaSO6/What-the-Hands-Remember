"""Extract pre-registered LIBERO-Spatial frame triples locally on the data host."""
from pathlib import Path
import hashlib,json,sys,os
import numpy as np
from PIL import Image, __version__ as pil_version
import h5py
root=Path(os.environ.get('LIBERO_LAB',Path.home()/'robot_coupling_20261108'))
src=root/'datasets/LIBERO/libero_spatial'
out=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text())
def emit(name,records):
    p=out/name
    if '--verify'in sys.argv:
        assert read(p)==records
    else:
        with p.open('x')as f:json.dump(records,f,indent=2,ensure_ascii=False);f.write('\n')
def main():
    assert __debug__
    manifest=read(root/'manifests/dataset-files.json')
    assert manifest['source']=='yifengzhu-hf/LIBERO-datasets'
    assert manifest['revision']=='f13aa24a3da8c43c7225569f28c562979fa0e35a'
    files=sorted(src.glob('*_demo.hdf5'))
    assert len(files)==10
    raw={v['path']:v for v in manifest['files']}
    tasks=[];rows=[]
    for task,p in enumerate(files):
        rel=p.relative_to(root).as_posix()
        entry=raw[rel]
        assert p.stat().st_size==entry['bytes']
        if '--verify'in sys.argv:assert sha(p)==entry['sha256']
        with h5py.File(p,'r') as f:
            d=f['data']
            assert d.attrs['macros_image_convention']=='opengl' and len(d)==50
            command=json.loads(d.attrs['problem_info'])['language_instruction']
            tasks.append(dict(task=task,file=p.name,instruction=command,bytes=p.stat().st_size,sha256=entry['sha256'],demos=len(d),source_tag=str(d.attrs['tag'])))
            for i in range(20):
                k=task*20+i
                g=d[f'demo_{i}'];h=d[f'demo_{20+i}']
                T=len(g['actions']);U=len(h['actions'])
                t1=T//4;t2=3*T//4;tx=U//2
                assert 0<=t1<t2<T and 0<=tx<U
                row=dict(id=k,task=task,demo=i,instruction=command,time1=t1,time2=t2,other_demo=20+i,other_time=tx,length=T,other_length=U,source_file=p.name)
                for code,grp,t,n in (('a',g,t1,T),('b',g,t2,T),('x',h,tx,U)):
                    data=grp['obs/agentview_rgb']
                    assert data.shape==(n,128,128,3)and data.dtype==np.uint8
                    image=data[t]
                    name=f'{k:03d}_{code}.png';fp=out/name
                    if '--verify'not in sys.argv:
                        with fp.open('xb')as buf:Image.fromarray(np.flipud(image)).save(buf,format='PNG')
                    with Image.open(fp)as pic:
                        assert pic.mode=='RGB' and pic.size==(128,128) and pic.format=='PNG'
                        assert np.array_equal(np.asarray(pic)[::-1,:,:],image)
                    row[code]=name
                rows.append(row)
        print(task,p.name,'verified',flush=True)
    assert len(rows)==200 and [r['id']for r in rows]==list(range(200)) and len(list(out.glob('*.png')))==600
    emit('meta.json',rows)
    emit('source.json',dict(source=manifest['source'],revision=manifest['revision'],source_url='https://huggingface.co/datasets/'+manifest['source']+'/tree/'+manifest['revision']+'/libero_spatial',manifest_sha256=sha(root/'manifests/dataset-files.json'),protocol_sha256=sha(out/'PROTOCOL.md'),script_sha256=sha(Path(__file__)),camera='obs/agentview_rgb',transform='output[y,x,:]=input[127-y,x,:]',rendering='official human simulator demonstration',h5py=h5py.__version__,numpy=np.__version__,Pillow=pil_version,tasks=tasks))
    print('200 triples, 600 frames, all pixels reproduced exactly. meta.json',sha(out/'meta.json'))
if __name__=='__main__':main()
