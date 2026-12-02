import json
import os
import subprocess
import sys

import numpy as np

alt_name = os.environ.get('NX_CLAMP_NAME', 'clamp1')
alt_clamp = float(os.environ.get('NX_CLAMP_VALUE', '1.0'))
env = os.environ.copy()
env['NX_BENCH_ALTS'] = json.dumps([
    {'name': alt_name, 'settings': {'train': {'reward_clamp': alt_clamp}}}
])
run = subprocess.run(
    [sys.executable, '-m', 'scripts.nx_honest_holdout_bench'],
    env=env, capture_output=True, text=True)
rows = []
for line in run.stdout.splitlines():
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        continue
    if row.get('phase') in ('train', 'holdout'):
        rows.append(row)
if len(rows) != 4:
    raise SystemExit(json.dumps({'error': 'expected 4 rows', 'rows': rows,
                                 'stderr': run.stderr[-1000:]}))

def group(phase, variant):
    found = [r for r in rows if r['phase'] == phase and r['variant'] == variant]
    if len(found) != 1:
        raise SystemExit(json.dumps({'error': 'duplicate rows', 'phase': phase, 'variant': variant}))
    return found[0]

base_train = group('train', 'base')
alt_train = group('train', alt_name)
base_hold = group('holdout', 'base')
alt_hold = group('holdout', alt_name)
n = min(len(base_hold['returns']), len(alt_hold['returns']))
delta = np.asarray(alt_hold['returns'][:n], dtype=float) - np.asarray(base_hold['returns'][:n], dtype=float)
rng = np.random.default_rng(7)
idx = rng.integers(0, n, size=(2000, n))
lower = float(np.sort(delta[idx].mean(axis=1))[49])
out = {
    'variant': alt_name,
    'reward_clamp': alt_clamp,
    'train_base': base_train['mean_reward'],
    'train_alt': alt_train['mean_reward'],
    'holdout_base': base_hold['mean_reward'],
    'holdout_alt': alt_hold['mean_reward'],
    'holdout_paired_delta': round(float(delta.mean()), 4),
    'holdout_bootstrap_lower': round(lower, 4),
    'train_not_regressed': alt_train['mean_reward'] >= base_train['mean_reward'],
    'holdout_gate_pass': lower > 0,
    'rows': rows,
}
print(json.dumps(out, separators=(',', ':')))
