"""CP-10d 0049: make_submit.py --sweep-safe / --sweep-held (sweep D, docs/SWEEP_D.md "ADOPTED").

test_held_set_is_exactly_what_adoption_can_change
    Every sweep-D outcome (beta_P in {0.25, 0.5, 0.75}, lr_F in {0.005, 0.02}) is applied to a copy of config/ the way
    the ADOPTED amendment describes it: fedhera_d_beta added to the method's config files, local_lr added to every
    CIFAR-100 file that declares `method: fedhera`. A Stage D run is changed if its resolved config differs from the
    original. The held set of make_submit.held_reason equals (changed under some outcome) | (all of S5, whose
    reference is the method). No safe run's config changes under any outcome. FedHera-D arms do not exist yet; an arm
    with fedhera_d_beta > 0 is held.
test_split_pins_and_held_submit
    The safe and held parts partition the plan; every group keeps the device model of the full plan in both parts;
    submit_safe.sh and sweep_pins.json are written; --sweep-held later writes exactly the held runs on the pinned
    models with job ids after the safe ones, and refuses when a safe run's config has changed.
test_stats_withholds_until_complete
    Every family that involves the method is WITHHELD while the method's runs are missing, even with every other run
    complete; the families that do not involve the method (S4, plug-in minus plain) are listed (they can show a
    verdict from safe runs alone).
"""
import json
import os
import shutil
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'scripts', 'stage_d'))
import make_submit as MS  # noqa: E402
import plan as P  # noqa: E402
import registry as R  # noqa: E402

WINNER = 'fedhera_prismagg_m2'
ALL = ('P', 'S1', 'S2', 'S3', 'S4', 'S5')


def _resolve(root, config):
    from mmengine.config import Config
    return Config.fromfile(os.path.join(root, config)).to_dict()


def test_held_set_is_exactly_what_adoption_can_change(tmp_path):
    runs = R.jobs(WINNER, check=False, blocks=ALL)
    configs = sorted({j['config'] for j in runs})
    orig = {c: _resolve(os.path.join(REPO, 'config'), c) for c in configs}
    method_files = sorted({j['config'] for j in runs if j['arm'] == WINNER})
    changed = set()
    for beta in (0.25, 0.5, 0.75):
        for lr in (0.005, 0.02):
            root = tmp_path / f'b{beta}_lr{lr}'
            shutil.copytree(os.path.join(REPO, 'config'), root)
            for c in method_files:
                with open(root / c, 'a') as f:
                    f.write(f'\nfedhera_d_beta: {beta}\n')
            for dirpath, _, files in os.walk(root / 'experiments'):
                for n in files:
                    p = os.path.join(dirpath, n)
                    rel = os.path.relpath(p, root)
                    cifar = '/cifar100/' in rel or rel.startswith('experiments/fedprism_cp10/')
                    if cifar and n.endswith('.yaml') and any(x.strip() == 'method: fedhera' for x in open(p)):
                        with open(p, 'a') as f:
                            f.write(f'\nlocal_lr: {lr}\n')
            new = {c: _resolve(str(root), c) for c in configs}
            changed |= {c for c in configs if new[c] != orig[c]}
            shutil.rmtree(root)
    want = {(j['config'], j['seed']) for j in runs if j['config'] in changed or j['block'] == 'S5'}
    held = {(j['config'], j['seed']) for j in runs if MS.held_reason(j, WINNER) is not None}
    assert held == want
    safe = [j for j in runs if MS.held_reason(j, WINNER) is None]
    assert safe and not {j['config'] for j in safe} & changed
    assert not [j for j in safe if j['arm'] == WINNER or j['block'] == 'S5']
    assert not [j for j in safe if j['dataset'] == 'cifar100' and j['arm'].startswith('fedhera')]
    assert {j['arm'] for j in runs if j['dataset'] != 'cifar100' and MS.held_reason(j, WINNER) is None
            and j['arm'].startswith('fedhera')} == {'fedhera_m1', 'fedhera_m2'}       # their lr is not tuned
    fake = dict(runs[0], config='x.yaml', arm='fedhera_m2_d05', block='P', dataset='ledgar')
    MS._CFG['x.yaml'] = {'method': 'fedhera', 'fedhera_d_beta': 0.5}
    assert MS.held_reason(fake, WINNER) == 'FedHera-D'
    del MS._CFG['x.yaml']


def _meas(blocks):
    meas = {}
    for j in R.jobs(WINNER, check=False, blocks=blocks):
        for g in P.GPUS:
            meas[(j['setting_key'], R.timing_arm(j['arm']), g)] = (10.0, 't')
    return meas


def test_split_pins_and_held_submit(tmp_path, monkeypatch):
    monkeypatch.setattr(P, 'RTX_FIRST', False)   # CP-10d 0051: both models placed, so the pins are exercised
    blocks = ('P', 'S1', 'S2', 'S3', 'S5')
    meas = _meas(blocks)
    pk = {(j['dataset'], j['arm']): 6.0 for j in R.jobs(WINNER, check=False, blocks=blocks)}
    for k in ('SAFE_OUT', 'HELD_OUT', 'PINS'):
        monkeypatch.setattr(MS, k, str(tmp_path / os.path.basename(getattr(MS, k))))

    def build_fn(exclude=(), keep=None, pins=None):
        return P.build(WINNER, meas, allow_proxy=True, pk=pk, blocks=blocks, exclude=exclude, keep=keep, pins=pins)
    full = build_fn()
    pin = {(j['dataset'], j['setting_key'], j['seed']): j['gpu'] for j in full}
    assert len(set(pin.values())) == 2                                   # both models in use, so pins matter
    lines = []
    safe, held = MS.sweep_safe(build_fn, full, WINNER, blocks, out=lines.append)
    key = lambda r: (r['config'], r['seed'])   # noqa: E731
    s_runs = [key(r) for j in safe for r in j['runs']]
    h_runs = [key(r) for j in held for r in j['runs']]
    f_runs = [key(r) for j in full for r in j['runs']]
    assert sorted(s_runs + h_runs) == sorted(f_runs) and not set(s_runs) & set(h_runs)
    for j in safe + held:
        assert j['gpu'] == pin[(j['dataset'], j['setting_key'], j['seed'])]
    assert all(MS.held_reason(r, WINNER) is None for j in safe for r in j['runs'])
    assert all(MS.held_reason(r, WINNER) is not None for j in held for r in j['runs'])
    assert open(MS.SAFE_OUT).read().count('\n') == len(safe)
    d = json.load(open(MS.PINS))
    assert d['next_job_id'] == len(safe) and len(d['pins']) == len(pin) and len(d['safe_runs']) == len(set(s_runs))
    assert any(x.startswith('SAFE: ') for x in lines) and any(x.startswith('HELD (as configured now') for x in lines)
    assert any('safe then held' in x for x in lines) and any('held runs by reason' in x for x in lines)
    later = MS.sweep_held(build_fn, WINNER, out=lines.append)
    assert sorted(key(r) for j in later for r in j['runs']) == sorted(h_runs)
    assert all(j['gpu'] == pin[(j['dataset'], j['setting_key'], j['seed'])] for j in later)
    first = open(MS.HELD_OUT).readline().split()
    assert first[4] == str(len(safe))                                    # job ids continue after the safe part
    d['safe_runs'][0][2] = '0' * 64                                      # a safe run's config "changed"
    json.dump(d, open(MS.PINS, 'w'))
    assert MS.sweep_held(build_fn, WINNER, out=lines.append) is None and 'changed or missing' in lines[-1]


def test_stats_withholds_until_complete():
    import stats as ST
    fp = R.result_arm(WINNER)
    runs = {}
    for j in R.jobs(WINNER, check=False, blocks=ALL):
        if j['arm'] == WINNER:
            continue                                                     # the method's runs do not exist yet
        ev = [{'round': t, 'test_acc': 0.5} for t in range(20)]
        runs[(j['setting_key'], j['result_arm'], j['seed'])] = dict(complete=True, ev=ev, n_rounds=20,
                                                                    expected_rounds=20, model='L40S', gpu='L40S',
                                                                    man={'prism': {'prism_eval_isolate_rng': True}})
    involving, other = [], []
    for fam, label, arm, members in ST.families(WINNER):
        rows, complete, have, want = ST.family_rows(runs, arm, members)
        if arm == fp or fam == 'SECONDARY S5':
            involving.append(fam)
            assert not complete and have == 0 and all(r['verdict'] == 'WITHHELD' for r in rows), (fam, label)
        else:
            other.append((fam, label))
    assert involving and {f for f, _ in other} == {'SECONDARY S4'}


def test_original_rows_get_their_device(tmp_path):
    """An original-engine smoke row has no 'gpu' (no run manifest), only main.py's peak record device: it is now
    measured on that model, and the arm's non-main jobs get the main-setting proxy like every other arm."""
    f = tmp_path / 'smoke.json'
    json.dump([{'dataset': 'cifar100', 'setting': 'pat10_roc631', 'arm': 'fedhello_original', 'ok': True,
                's_round_full': 50.0, 'peak_gpu': 'NVIDIA L40S', 'smoke_job': 7}], open(f, 'w'))
    meas = P.measurements([str(f)])
    assert meas[('cifar100/pat10_roc631', 'fedhello_original', 'L40S')][0] == 50.0
    other = [j for j in R.jobs(WINNER, check=False, blocks=('S1',)) if j['arm'] == 'fedhello_original'
             and j['dataset'] == 'cifar100']
    assert other
    s, src = P.lookup(meas, other[0]['setting_key'], 'fedhello_original', 'L40S', 'cifar100', True,
                      config=other[0]['config'])
    assert s is not None and src.startswith('proxy: main')


def test_cut_prefers_s2_on_llm_first():
    def job(gpu, h, ds, block, key):
        return dict(dataset=ds, setting_key=key, seed=10, gpu=gpu, expected_h=h, limit_h=2 * h, blocks=[block],
                    arms=['a'], runs=[{'block': block}])
    big = ([job('RTX6000', 300.0, 'natural_instruction', 'S2', f'n{i}') for i in range(6)] +
           [job('RTX6000', 400.0, 'cifar100', 'S1', f's{i}') for i in range(8)])
    lines = []

    def build_fn(exclude=()):
        return [j for j in big if (j['blocks'][0], j['dataset']) not in exclude]
    MS.cut_report(build_fn, big, out=lines.append)
    alt = [x for x in lines if x.startswith('cut preferring S2 on NI / Dolly-15k first')]
    assert alt and 'S2 natural_instruction' in alt[0].split(':')[-1].split(',')[0]


def test_stats_blinded_until_the_method_is_complete():
    """report() and secondary_endpoints() show no metric of any arm (S4 and the descriptive endpoints included) until
    every planned run of the method is complete; then they run as before."""
    import stats as ST
    fp = R.result_arm(WINNER)
    planned = R.jobs(WINNER, check=False, blocks=ALL)
    runs = {}
    for j in planned:
        ev = [{'round': t, 'test_acc': 0.5 + (0.01 if j['result_arm'] == fp else 0.0) + 0.001 * j['seed'] * (t % 2)}
              for t in range(20)]
        runs[(j['setting_key'], j['result_arm'], j['seed'])] = dict(
            complete=True, ev=ev, n_rounds=20, expected_rounds=20, model='L40S', gpu='L40S',
            man={'prism': {'prism_eval_isolate_rng': True}})
    one = next(k for k in runs if k[1] == fp)
    partial = {k: v for k, v in runs.items() if k != one}                 # one method run missing
    for data, blinded in ((partial, True), ({k: v for k, v in runs.items() if k[1] != fp}, True), (runs, False)):
        lines = []
        res = ST.report(data, WINNER, out=lines.append)
        rows = ST.secondary_endpoints(data, WINNER, out=lines.append)
        text = '\n'.join(lines)
        if blinded:
            assert res == [] and rows == [] and 'BLINDED (significance)' in text
            assert 'BLINDED (secondary endpoints)' in text
            body = [x for x in lines if not x.lstrip('\n').startswith('################')]
            assert body and all('BLINDED' in x or x.endswith(' complete') for x in body), body[:5]
            assert ST.method_status(data, WINNER)[0] is False
        else:
            assert res and rows and 'BLINDED' not in text and any(f == 'SECONDARY S4' for f, _, _, _ in res)
    ok, have, want = ST.method_status(partial, WINNER)
    assert not ok and have == want - 1 and want == len({(j['setting_key'], j['seed']) for j in planned
                                                        if j['result_arm'] == fp})
