"""Recalculate two known batches without reading aggregate success or changing any assignment."""
from scene import *
import codec,paired_dev as batch,torch,json
from plus_adapter import attach
s=sys.argv[1]
setup(s);e0.seed_all(7);torch.backends.cuda.matmul.allow_tf32=False
pol=e0.Policy()
z=json.loads((root/'harchive/extra_closed'/f'{s}_0_0_WF3.json').read_bytes())
with torch.inference_mode():
    attach(pol,'WF3',s)
    frame=[dict(np.load(root/'scene'/f'{s}_0_{i:02}.npz'))for i in range(10)]
    a,t,c,secs=batch.predict(pol,[r['img']for r in frame],str(frame[0]['lang']),'WF3')
    assert np.array_equal(t,np.array([r[0][0]for r in z['history']]))
    assert np.array_equal(a,np.array([r[0][1]for r in z['history']])) and c==z['cost'][0]
    print('MATCH',s,10,c,torch.cuda.max_memory_allocated(),flush=True)
