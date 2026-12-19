"""Validate an independently sampled split. Report no per-arm or aggregate outcomes."""
from pathlib import Path
import csv,json,shutil,hashlib,sys
base=Path(sys.argv[1])
trial=base/'private/run'
dev=Path('dev')
def rows(path):
    with path.open()as f:return list(csv.DictReader(f))
def sha(path):
    h=hashlib.sha256()
    with path.open('rb')as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    info=json.loads((trial/'summary.json').read_text())
    initial=json.loads((dev/'summary.json').read_text())
    for k in ['input_hashes','cup_scale','environment','python','arm','mug_mass']:
        assert info[k]==initial[k],k
    count,seed=[int(x) for x in sys.argv[2:]]
    assert info['count']==count and seed==info['seed'] and info['reverse_exact']==count*2
    assert seed not in [initial['seed'],1841]
    cal=rows(trial/'calibration.csv')
    assert len(cal)==count
    assert [int(r['scene'])for r in cal]==list(range(count))
    hashes={r['initial_sha256']for r in cal}
    assert len(hashes)==count and not hashes.intersection(x['initial_sha256']for x in rows(dev/'calibration.csv'))
    for r in cal:
        assert sha(trial/'frames'/('%03d.png'%int(r['scene'])))==r['frame_sha256']
    pub=base/'public'
    pub.mkdir()
    shutil.copytree(trial/'frames',pub/'frames')
    shutil.copyfile(trial/'calibration.csv',pub/'calibration.csv')
    sums=base/'sealed.sha256'
    sums.write_text(''.join(sha(f)+'  '+str(f.relative_to(base))+'\n' for f in sorted((base/'private').rglob('*')) if f.is_file()))
    (base/'READY.json').write_text(json.dumps({'n':count,'seed':seed,'source':sha(Path('panda.py')),'calibration':sha(pub/'calibration.csv'),'sealed':sha(sums)},indent=2)+'\n')
if __name__=='__main__':main()
