"""Download and verify just the public LIBERO subset used for one-step CPU trials."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import threading

import requests
import yaml


ROOT = Path(__file__).resolve().parent
SOURCE = json.loads((ROOT / 'libero_files.json').read_text())
URL = f"https://raw.githubusercontent.com/Lifelong-Robot-Learning/LIBERO/{SOURCE['commit']}/"
LOCAL = threading.local()


def ensure(relative, offline):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(relative)
    expected = SOURCE['sha256'][relative]
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Existing file differs from published checksum: {relative}')
        return
    if offline:
        raise FileNotFoundError(relative)
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = requests.Session()
    for trial in range(3):
        try:
            response = LOCAL.session.get(URL + relative, timeout=40)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != expected:
                raise ValueError(f'Download integrity error for {relative}')
            break
        except requests.RequestException:
            if trial == 2:
                raise
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        f.write(response.content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true', help='Only verify the local files')
    args = parser.parse_args()
    with ThreadPoolExecutor(6) as workers:
        list(workers.map(lambda name: ensure(name, args.offline), SOURCE['sha256']))
    base = ROOT / 'libero/libero'
    config = ROOT / 'fixtures/config.yaml'
    expected = dict(benchmark_root=str(base), bddl_files=str(base / 'bddl_files'), assets=str(base / 'assets'))
    config.parent.mkdir(exist_ok=True)
    if config.exists():
        if yaml.safe_load(config.read_text()) != expected:
            raise ValueError(f'Please move stale config {config} before rebuilding')
    else:
        with config.open('x') as f:
            yaml.safe_dump(expected, f)
    print(f"Verified {len(SOURCE['sha256'])} files at {SOURCE['commit']}")


if __name__ == '__main__':
    main()
