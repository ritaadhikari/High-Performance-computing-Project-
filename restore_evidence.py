#!/usr/bin/env python3
"""Verify and restore recorded evidence. Uses only the Python standard library."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile

root = Path(__file__).resolve().parent
archive = root / 'evidence/recorded_evidence.zip'
manifest_name = '_evidence_manifest.json'
if not archive.is_file():
    raise SystemExit('STOP: evidence/recorded_evidence.zip is missing.')
pending = []
unchanged = 0
with zipfile.ZipFile(archive) as z:
    names = z.namelist()
    if len(names) != len(set(names)):
        raise SystemExit('STOP: duplicate archive entries.')
    manifest = json.loads(z.read(manifest_name))
    if manifest.get('format') != 1:
        raise SystemExit('STOP: unsupported evidence manifest.')
    files = manifest['files']
    if set(names) != set(files) | {manifest_name}:
        raise SystemExit('STOP: archive entries do not match the evidence manifest.')
    # Validate everything before writing any files. Existing different files are kept.
    for name, expected in files.items():
        rel = PurePosixPath(name)
        target = root / name
        if rel.is_absolute() or '..' in rel.parts or '\\' in name or name != rel.as_posix():
            raise SystemExit('STOP: invalid evidence path.')
        if not target.resolve().is_relative_to(root):
            raise SystemExit('STOP: evidence path leaves the repository.')
        info = z.getinfo(name)
        if stat.S_ISLNK(info.external_attr >> 16):
            raise SystemExit('STOP: symbolic-link archive entry.')
        data = z.read(name)
        if len(data) != expected['bytes'] or hashlib.sha256(data).hexdigest() != expected['sha256']:
            raise SystemExit('STOP: damaged evidence: ' + name)
        if target.exists():
            if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != expected['sha256']:
                raise SystemExit('STOP: existing file differs and was kept: ' + name + '\nUse a fresh repository copy to restore the submitted evidence.')
            unchanged += 1
        else:
            pending.append(name)
    for name in pending:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as f:
            f.write(z.read(name))
print(f'PASS: verified {len(files)} recorded evidence files; restored {len(pending)}; already present {unchanged}.')
print('Recorded binary files are historical artifacts. Rebuild for your computer before execution.')
print('No experiments were run and no existing different files were overwritten.')
