#!/usr/bin/env python3
"""Retrieve supplemental experiment data and reconstruct the recorded layout."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parent
REPOSITORY = 'BaSO6/What-the-Hands-Remember'
TAG = 'research-data-20261219'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def checked_path(relative):
    path = (ROOT / relative).resolve()
    if ROOT not in path.parents:
        raise ValueError(f'Invalid archive path: {relative}')
    return path


def verify(path, row):
    return (path.is_file() and path.stat().st_size == int(row['bytes'])
            and sha256(path) == row['sha256'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download-dir', type=Path, default=ROOT / '.data-cache')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    with (ROOT / 'FILE_MANIFEST.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assets = json.loads((ROOT / 'DATA_ASSETS.json').read_text(encoding='utf-8'))
    args.download_dir.mkdir(parents=True, exist_ok=True)
    if not args.verify_only:
        for asset in assets:
            name = asset['asset']
            archive = args.download_dir / name
            if not archive.exists():
                subprocess.run(['gh', 'release', 'download', TAG, '--repo', REPOSITORY,
                                '--pattern', name, '--dir', str(args.download_dir)], check=True)
            if archive.stat().st_size != asset['bytes'] or sha256(archive) != asset['sha256']:
                raise ValueError(f'Archive checksum mismatch: {archive}')
            records = {row['path']: row for row in rows if row['storage'] == name}
            with zipfile.ZipFile(archive) as data:
                if set(data.namelist()) != set(records):
                    raise ValueError(f'Archive inventory mismatch: {archive}')
                for relative, row in records.items():
                    target = checked_path(relative)
                    if target.exists():
                        if not verify(target, row):
                            raise ValueError(f'Existing file differs: {relative}')
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with data.open(relative) as source, target.open('wb') as output:
                        shutil.copyfileobj(source, output)
                    if not verify(target, row):
                        raise ValueError(f'Extracted file differs: {relative}')
        for row in rows:
            if row['storage'] != 'alias':
                continue
            source = checked_path(row['same_as'])
            target = checked_path(row['path'])
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
    failures = [row['path'] for row in rows if not verify(checked_path(row['path']), row)]
    if failures:
        print('\n'.join(failures[:30]))
        raise SystemExit(f'{len(failures)} recorded files missing or mismatched')
    print(f'Verified all {len(rows)} recorded files.')


if __name__ == '__main__':
    main()
