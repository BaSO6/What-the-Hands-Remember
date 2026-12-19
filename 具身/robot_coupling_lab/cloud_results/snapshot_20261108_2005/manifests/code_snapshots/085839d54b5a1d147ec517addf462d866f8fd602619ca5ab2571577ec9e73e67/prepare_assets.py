"""Fetch public, pinned model/data assets. No paid APIs or credentials needed."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def archive_repo(owner, repo, branch, destination):
    destination = ROOT / "vendor" / destination
    if destination.exists():
        return
    meta_path = ROOT / "vendor_metadata" / ("libero_commit.json" if repo == "LIBERO" else "openvla_commit.json")
    revision = json.loads(meta_path.read_text())["sha"] if meta_path.exists() else branch
    url = f"https://codeload.github.com/{owner}/{repo}/tar.gz/{revision}"
    archive = ROOT / "vendor" / f"{repo}.tar.gz"
    print("Downloading source", url, flush=True)
    with urllib.request.urlopen(url, timeout=120) as src, open(archive, "wb") as out:
        shutil.copyfileobj(src, out, 8 * 1024 * 1024)
    with tarfile.open(archive) as tf:
        members = tf.getmembers()
        base = members[0].name.split('/')[0]
        for member in members:
            target = (ROOT / "vendor" / member.name).resolve()
            if not target.is_relative_to((ROOT / "vendor").resolve()):
                raise ValueError("Unsafe archive path")
            if member.issym() or member.islnk():
                raise ValueError("Unexpected link in source archive")
        tf.extractall(ROOT / "vendor")
    (ROOT / "vendor" / base).rename(destination)
    record = {"repository": f"https://github.com/{owner}/{repo}", "revision": revision,
              "archive_sha256": sha256(archive), "immutable_revision": revision != branch}
    (ROOT / "manifests" / f"{repo}-source.json").write_text(json.dumps(record, indent=2))


def model_assets():
    from huggingface_hub import snapshot_download
    meta = json.loads((ROOT / "vendor_metadata/model_metadata.json").read_text())
    snapshot_download(meta['id'], revision=meta['sha'], local_dir=ROOT / 'models/openvla-spatial',
                      max_workers=3, local_dir_use_symlinks=False)
    base = json.loads((ROOT / "vendor_metadata/base_model_metadata.json").read_text())
    snapshot_download(base['id'], revision=base['sha'], local_dir=ROOT / 'models/openvla-code',
                      allow_patterns=['*.py'], max_workers=3, local_dir_use_symlinks=False)
    code_dir = ROOT / 'models/openvla-code'
    (code_dir/'__init__.py').touch()
    records = []
    for folder in ['openvla-spatial','openvla-code']:
        for p in sorted((ROOT/'models'/folder).iterdir()):
            if p.is_file():
                print('Hashing',p.name,flush=True)
                records.append({'path':str(p.relative_to(ROOT)), 'bytes':p.stat().st_size, 'sha256':sha256(p)})
    (ROOT/'manifests/model-files.json').write_text(json.dumps({'model_revision':meta['sha'],
        'code_revision':base['sha'],'files':records},indent=2))


def demonstration_assets():
    from huggingface_hub import snapshot_download
    meta=json.loads((ROOT/'vendor_metadata/dataset_metadata.json').read_text())
    snapshot_download('yifengzhu-hf/LIBERO-datasets', repo_type='dataset', revision=meta['sha'],
                      allow_patterns=['README.md','libero_spatial/*'], local_dir=ROOT/'datasets/LIBERO',
                      local_dir_use_symlinks=False,max_workers=2)
    records=[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha256(p)}
             for p in sorted((ROOT/'datasets/LIBERO/libero_spatial').glob('*.hdf5'))]
    (ROOT/'manifests/dataset-files.json').write_text(json.dumps({'source':'yifengzhu-hf/LIBERO-datasets',
        'revision':meta['sha'],'files':records},indent=2))


if __name__=='__main__':
    for d in ['vendor','models','datasets','manifests']:(ROOT/d).mkdir(exist_ok=True)
    jobs=[(archive_repo,('Lifelong-Robot-Learning','LIBERO','master','LIBERO')),
          (archive_repo,('openvla','openvla','main','openvla')),
          (model_assets,()),(demonstration_assets,())]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(fn,*args) for fn,args in jobs]
        for f in futures:f.result()
