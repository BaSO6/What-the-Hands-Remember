"""Verify mutable source download against pinned upstream archive content."""
from prepare_assets import ROOT,sha256
import hashlib,json,tarfile,urllib.request,shutil

for repo,owner,meta in [('LIBERO','Lifelong-Robot-Learning','libero_commit.json'),('openvla','openvla','openvla_commit.json')]:
    revision=json.loads((ROOT/'vendor_metadata'/meta).read_text())['sha']
    archive=ROOT/'vendor'/f'{repo}-{revision}.tar.gz'
    if not archive.exists():
        with urllib.request.urlopen(f'https://codeload.github.com/{owner}/{repo}/tar.gz/{revision}',timeout=120) as src,open(archive,'wb') as dst:
            shutil.copyfileobj(src,dst)
    checked=0;errors=[]
    with tarfile.open(archive) as tf:
        for m in tf.getmembers():
            if not m.isfile():continue
            rel='/'.join(m.name.split('/')[1:]);p=ROOT/'vendor'/repo/rel
            expected=hashlib.sha256(tf.extractfile(m).read()).hexdigest()
            if not p.exists() or sha256(p)!=expected:errors.append(rel)
            checked+=1
    record={'revision':revision,'repository':f'https://github.com/{owner}/{repo}',
        'archive_sha256':sha256(archive),'checked_files':checked,'mismatches':errors,'immutable_revision':not errors}
    (ROOT/'manifests'/f'{repo}-pinned-verification.json').write_text(json.dumps(record,indent=2))
    print(repo,record,flush=True)
    assert not errors
