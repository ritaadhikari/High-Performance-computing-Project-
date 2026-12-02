#!/usr/bin/env python3
"""Check the recorded Linux evidence and its provenance without running MPI."""
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[1]
folder = root / 'mpi/results/benchmark'
meta = json.loads((folder / 'environment.json').read_text())
for name, expected in meta['source_sha256'].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name

files = sorted(folder.glob('job_*.json')) + sorted(folder.glob('own_reference_*.json'))
assert len(files) == 138
groups = defaultdict(set)
for path in files:
    record = json.loads(path.read_text())
    assert record['status'] == 'PASS'
    assert record['reps'] == 5 and len(record['samples_ms']) == 5
    assert all(math.isfinite(v) and v > 0 for v in record['samples_ms'])
    assert record['actual_local_threads'] == record['threads']
    key = tuple(record[k] for k in ('sweep', 'n', 'd', 'q', 'b', 'method', 'processes', 'threads', 'build'))
    pair = (record['session'], record['seed'])
    assert pair not in groups[key], f'duplicate {key} {pair}'
    groups[key].add(pair)
expected_pairs = {(s, seed) for s in (1, 2, 3) for seed in (42, 123)}
assert len(groups) == 23 and all(pairs == expected_pairs for pairs in groups.values())

costs = sorted(folder.glob('checkpoint_*.json'))
assert len(costs) == 12
for path in costs:
    record = json.loads(path.read_text())
    assert record['status'] == 'PASS' and record['completed'] == 6
    assert record['checkpoint_writes'] == {0: 0, 1: 6, 2: 3, 4: 2}[record['interval']]

validation = json.loads((root / 'mpi/results/validation/validation.json').read_text())
assert validation['status'] == 'PASS'
assert len(validation['kernel_results']) == validation['kernel_checks'] == 23
assert all(x['status'] == 'PASS' for x in validation['kernel_results'])
assert len(validation['restart_results']) == validation['checkpoint_restart_checks'] == 3
for record in validation['restart_results']:
    resumed = record['restart']
    assert record['failure']['exit_code'] != 0
    assert resumed['status'] == 'PASS'
    assert resumed['completed'] == 6
    assert resumed['resumed_from'] == record['checkpoint_completed']
    assert resumed['results_checksum'] == validation['uninterrupted']['results_checksum']
assert len(validation['negative_results']) == validation['negative_checks'] == 2
assert all(x['exit_code'] != 0 for x in validation['negative_results'])

summary = {'status': 'PASS', 'performance_jobs': 138, 'unique_configurations': 23,
           'session_seed_pairs_per_configuration': 6, 'checkpoint_cost_jobs': 12,
           'distributed_correctness_cases': 23, 'restart_cases': 3,
           'negative_checkpoint_cases': 2, 'recorded_source_and_library_hashes_match': True,
           'scope': 'Audit of recorded Linux single-host evidence, not a new MPI execution.'}
(root / 'audit/linux_evidence_check.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2))
