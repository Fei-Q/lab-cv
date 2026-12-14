#!/usr/bin/env python3
"""Check selected staged asset bytes without importing models or writing files."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify(manifest, root, ids):
    files = manifest['files']
    failures = []
    for key in dict.fromkeys(ids):
        item = files[key]
        relative = Path(item['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'Unsafe manifest path: {relative}')
        path = root / relative
        if not path.is_file():
            status = 'MISSING'
        elif item.get('bytes') is not None and path.stat().st_size != item['bytes']:
            status = 'SIZE MISMATCH'
        elif not item.get('sha256'):
            status = 'NO EXPECTED DIGEST'
        elif digest(path) != item['sha256']:
            status = 'HASH MISMATCH'
        else:
            status = 'OK'
        print(f'{status}: {key} ({relative})')
        if status != 'OK':
            failures.append(key)
    print(f'{len(set(ids))-len(failures)}/{len(set(ids))} selected files verified.')
    return int(bool(failures))


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=here,
                        help='Local asset root (default: assets/ beside this script)')
    parser.add_argument('--manifest', type=Path, default=here/'manifest.json')
    parser.add_argument('--profile', action='append', default=[])
    parser.add_argument('--asset', action='append', default=[])
    parser.add_argument('--list', action='store_true', help='List profiles and asset IDs')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if args.list:
        for name, ids in manifest['profiles'].items():
            print(f'{name}: {", ".join(ids)}')
        print('Asset IDs:', ', '.join(manifest['files']))
        return 0
    if not args.profile and not args.asset:
        parser.error('Select --profile or --asset (see --list).')
    unknown = set(args.profile)-set(manifest['profiles'])
    if unknown:
        parser.error(f'Unknown profiles: {sorted(unknown)}')
    ids = args.asset + [k for p in args.profile for k in manifest['profiles'][p]]
    unknown = set(ids)-set(manifest['files'])
    if unknown:
        parser.error(f'Unknown assets: {sorted(unknown)}')
    return verify(manifest, args.root, ids)


if __name__ == '__main__':
    raise SystemExit(main())
