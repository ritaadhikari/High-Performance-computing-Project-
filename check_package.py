#!/usr/bin/env python3
"""Check final package bytes without building or modifying anything."""
import hashlib
from pathlib import Path
import sys
root = Path(__file__).resolve().parent
manifest = root / 'SHA256SUMS'
if not manifest.is_file():
    raise SystemExit('FAIL: SHA256SUMS is missing.')
checked = 0
errors = []
for line in manifest.read_text().splitlines():
    expected, name = line.split('  ', 1)
    path = root / name
    if not path.is_file():
        errors.append(f'MISSING: {name}')
    elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        errors.append(f'CHANGED: {name}')
    checked += 1
if errors:
    print('\n'.join(errors))
    raise SystemExit(1)
print(f'PASS: {checked} packaged files match the final SHA-256 manifest.')
print('This verifies file integrity; it does not rerun experiments.')
