"""Compare downloaded large files to repository-published LFS checksums."""
import json,urllib.request
from runtime import ROOT,write_json

result=[]
for kind,metadata,manifest,prefix in [
    ('models','model_metadata.json','model-files.json','models/openvla-spatial/'),
    ('datasets','dataset_metadata.json','dataset-files.json','datasets/LIBERO/')]:
    original=json.loads((ROOT/'vendor_metadata'/metadata).read_text())
    url=f'https://hf-mirror.com/api/{kind}/{original["id"]}/revision/{original["sha"]}?blobs=true'
    with urllib.request.urlopen(url,timeout=120) as response:data=json.load(response)
    write_json(ROOT/'manifests'/f'{kind}-published-checksums.json',data)
    expected={f['rfilename']:f['lfs']['sha256'] for f in data['siblings'] if 'lfs' in f}
    files=json.loads((ROOT/'manifests'/manifest).read_text())['files']
    checks=[]
    for f in files:
        if not f['path'].startswith(prefix):continue
        name=f['path'][len(prefix):]
        if name in expected:checks.append({'file':name,'match':f['sha256']==expected[name]})
    record={'repository':original['id'],'revision':original['sha'],'source':url,'checks':checks,
        'all_checked_files_match':bool(checks) and all(c['match'] for c in checks)}
    result.append(record);print(record,flush=True)
write_json(ROOT/'manifests/published-checksum-verification.json',result)
assert all(r['all_checked_files_match'] for r in result)
