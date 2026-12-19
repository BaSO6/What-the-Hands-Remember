from pathlib import Path
import hashlib,numpy as np,json,sys
def digest(frame):
    return hashlib.sha256(str((frame.shape,frame.dtype.str)).encode()+frame.tobytes()).hexdigest()
def run(raw,store):
    a=np.load('input/inputs.npz')
    hashes=[json.loads(line) for line in Path('input/input_hashes.jsonl').read_text().splitlines()]
    assert len(hashes)==320
    store.mkdir(exist_ok=True,parents=True)
    for i,(world,tick) in enumerate(zip(a['world'],a['clock'])):
        fp,=(raw/'runs').glob('e1_dev40_*/'+world+'/A_native_external_history.npz')
        with np.load(fp,allow_pickle=False) as f:frames=f['images'][tick-7:tick+1].copy()
        assert frames.dtype==np.uint8 and frames.shape==(8,224,224,3)
        for j,im in enumerate(frames):
            r=hashes[i*8+j];assert r['world']==world and r['tick']==tick-7+j and digest(im)==r['image_sha']
            (store/f'{i*8+j:03}.rgb').write_bytes(im.tobytes())
    print('320 input frame hashes matched')
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
